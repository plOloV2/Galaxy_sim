#include <errno.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "backend.h"
#include "star_data.h"
#include "version.h"


#define DEFAULT_TEST_RUNS     100U
#define WARMUP_RUNS           5U
#define PROGRESS_INTERVAL_S   0.25
#define EPSILON_REL           (_Float32)(1e-4f)
#define EPSILON_ABS           (_Float32)(1e-5f)

#define DEFAULT_OUTPUT_PREFIX "benchmark"
#define MAX_FILENAME_LEN      512


typedef struct {
    const char* name;
    bool        is_gpu;
    void (*prepare)(const StarData*);
    void (*step)(StarData*);
    void (*sync_to_host)(StarData*);
    void (*cleanup)(void);
} AlgorithmEntry;


static const AlgorithmEntry ALGORITHMS[] = {
    {"basic_cpu",         false, nullptr,             &single_core_basic, nullptr,                  nullptr},
    {"single_core_naive", false, nullptr,             &single_core_naive, nullptr,                  nullptr},
    {"single_core_simd",  false, nullptr,             &single_core_simd,  nullptr,                  nullptr},
    {"multi_core_basic",  false, nullptr,             &multi_core_basic,  nullptr,                  nullptr},
    {"multi_core_naive",  false, nullptr,             &multi_core_naive,  nullptr,                  nullptr},
    {"multi_core_simd",   false, nullptr,             &multi_core_simd,   nullptr,                  nullptr},
#ifdef OPENMP_GPU
    {"gpu_openmp",        true,  &gpu_openmp_prepare, &gpu_openmp_step,   &gpu_openmp_sync_to_host, &gpu_openmp_cleanup},
#endif
#ifdef SYCL_GPU
    {"gpu_sycl",          true,  &gpu_sycl_prepare,   &gpu_sycl_step,     &gpu_sycl_sync_to_host,   &gpu_sycl_cleanup},
#endif
#ifdef CUDA_GPU
    {"gpu_cuda",          true,  &gpu_cuda_prepare,   &gpu_cuda_step,     &gpu_cuda_sync_to_host,   &gpu_cuda_cleanup},
#endif
};


#define NUM_ALGORITHMS (sizeof(ALGORITHMS) / sizeof(ALGORITHMS[0]))


static void print_available_algorithms(FILE* stream){

    fprintf(stream, "Available algorithms:\n");

    size_t gpu_count = 0;
    const char* single_gpu_name = nullptr;

    for(size_t i = 0; i < NUM_ALGORITHMS; i++){
        if(!ALGORITHMS[i].is_gpu){
            fprintf(stream, "  - %s\n", ALGORITHMS[i].name);
        } else {
            gpu_count++;
            single_gpu_name = ALGORITHMS[i].name;
        }
    }

    if(gpu_count == 1){
        fprintf(stream, "  - gpu (%s)\n", single_gpu_name);
    } else if(gpu_count > 1){
        fprintf(stream, "  - gpu (all compiled:");
        for(size_t i = 0; i < NUM_ALGORITHMS; i++){
            if(ALGORITHMS[i].is_gpu){
                fprintf(stream, " %s", ALGORITHMS[i].name);
            }
        }
        fprintf(stream, ")\n");

        for(size_t i = 0; i < NUM_ALGORITHMS; i++){
            if(ALGORITHMS[i].is_gpu){
                fprintf(stream, "  - %s\n", ALGORITHMS[i].name);
            }
        }
    } else {
        fprintf(stream, "  (no GPU backend compiled)\n");
    }

}


static void print_usage(FILE* stream, const char* prog_name){

    fprintf(stream,
        "Usage: %s [options] <size1> [size2 ...]\n"
        "\n"
        "Options:\n"
        "  -a, --algo <list>     Comma-separated algorithms to run (repeatable; default: all)\n"
        "  -s, --seed <uint64>   PRNG seed (> 0)\n"
        "  -o, --output <prefix> Output CSV prefix (default: %s)\n"
        "  -l, --list-algos      List available algorithms and exit\n"
        "  -h, --help            Show this help message and exit\n\n",
        prog_name, DEFAULT_OUTPUT_PREFIX);
    print_available_algorithms(stream);

}


[[nodiscard]] static bool parse_seed(const char* arg, uint64_t* out_seed){

    if(arg == nullptr || arg[0] == '\0' || arg[0] == '-')
        return false;

    errno = 0;
    char* endptr = nullptr;
    unsigned long long val = strtoull(arg, &endptr, 10);

    if(endptr == arg || *endptr != '\0' || errno == ERANGE || val == 0)
        return false;

    *out_seed = (uint64_t)val;
    return true;

}


/** Parses comma-separated algorithm names into a boolean selection mask. */
[[nodiscard]] static bool parse_algorithms(
    int algo_count,
    char* algo_args[],
    bool selected[static NUM_ALGORITHMS]
){

    if(algo_count == 0)
    {
        for(size_t a = 0; a < NUM_ALGORITHMS; a++){
            selected[a] = true;
        }
        return true;
    }

    for(size_t a = 0; a < NUM_ALGORITHMS; a++){
        selected[a] = false;
    }

    for(int i = 0; i < algo_count; i++){

        const char* p = algo_args[i];
        if(p == nullptr || *p == '\0')
        {
            fprintf(stderr, "ERROR: Empty algorithm argument.\n");
            print_available_algorithms(stderr);
            return false;
        }

        while(true){

            const char* comma = strchr(p, ',');
            size_t len = (comma != nullptr) ? (size_t)(comma - p) : strlen(p);

            if(len == 0)
            {
                fprintf(stderr, "ERROR: Empty algorithm name in '%s'.\n", algo_args[i]);
                print_available_algorithms(stderr);
                return false;
            }

            bool matched = false;

            if(len == 3 && strncmp(p, "gpu", 3) == 0)
            {
                bool any_gpu = false;
                for(size_t a = 0; a < NUM_ALGORITHMS; a++){
                    if(ALGORITHMS[a].is_gpu){
                        selected[a] = true;
                        any_gpu = true;
                    }
                }
                if(!any_gpu)
                {
                    fprintf(stderr, "ERROR: 'gpu' requested, but no GPU backend was compiled.\n");
                    print_available_algorithms(stderr);
                    return false;
                }
                matched = true;
            }
            else
            {
                for(size_t a = 0; a < NUM_ALGORITHMS; a++){
                    if(strlen(ALGORITHMS[a].name) == len && strncmp(ALGORITHMS[a].name, p, len) == 0)
                    {
                        selected[a] = true;
                        matched = true;
                        break;
                    }
                }
            }

            if(!matched)
            {
                fprintf(stderr, "ERROR: Unknown algorithm '%.*s'.\n", (int)len, p);
                print_available_algorithms(stderr);
                return false;
            }

            if(comma == nullptr)
                break;

            p = comma + 1;

        }

    }

    return true;

}


/** Parses and validates galaxy sizes from command-line arguments. */
[[nodiscard]] static bool parse_sizes(int size_count, char* size_args[], uint32_t* out_sizes){

    for(int i = 0; i < size_count; i++){

        const char* arg = size_args[i];
        if(arg == nullptr || arg[0] == '\0' || arg[0] == '-')
        {
            fprintf(stderr, "ERROR: Invalid Galaxy size argument '%s' (must be >= 2).\n",
                    arg != nullptr ? arg : "");
            return false;
        }

        errno = 0;
        char* endptr = nullptr;
        unsigned long long val = strtoull(arg, &endptr, 10);

        if(endptr == arg || *endptr != '\0' || errno == ERANGE || val < 2 || val > UINT32_MAX)
        {
            fprintf(stderr, "ERROR: Invalid Galaxy size argument '%s' (must be between 2 and %u).\n",
                    arg, UINT32_MAX);
            return false;
        }

        out_sizes[i] = (uint32_t)val;

    }

    return true;

}


/** Frees all tables inside a StarData structure. */
static void free_StarData(StarData* data){
    if(data == nullptr)
        return;

    _Float32** table[NUM_TABLES] = {
        &data->pos_x, &data->pos_y, &data->pos_z,
        &data->v_x,   &data->v_y,   &data->v_z,
        &data->mass
    };

    for(size_t i = 0; i < NUM_TABLES; i++){
        free(*table[i]);
        *table[i] = nullptr;
    }

}


/** Copies all 7 star tables from src to dst (both must be allocated with the same N_stars). */
static void copy_StarData(StarData* dst, const StarData* src){

    size_t bytes = src->N_stars * sizeof(_Float32);

    _Float32* dst_table[NUM_TABLES] = {
        dst->pos_x, dst->pos_y, dst->pos_z,
        dst->v_x,   dst->v_y,   dst->v_z,
        dst->mass
    };

    const _Float32* src_table[NUM_TABLES] = {
        src->pos_x, src->pos_y, src->pos_z,
        src->v_x,   src->v_y,   src->v_z,
        src->mass
    };

    for(size_t i = 0; i < NUM_TABLES; i++){
        memcpy(dst_table[i], src_table[i], bytes);
    }

}


#ifndef NDEBUG
/**
 * Compares candidate results against reference basic_cpu results using:
 * |a - b| <= EPSILON_ABS + EPSILON_REL * max(|a|, |b|)
 */
[[nodiscard]] static bool verify_StarData(const StarData* ref, const StarData* candidate){
    if(ref->N_stars != candidate->N_stars)
        return false;

    const _Float32* ref_table[NUM_TABLES] = {
        ref->pos_x, ref->pos_y, ref->pos_z,
        ref->v_x,   ref->v_y,   ref->v_z,
        ref->mass
    };

    const _Float32* cand_table[NUM_TABLES] = {
        candidate->pos_x, candidate->pos_y, candidate->pos_z,
        candidate->v_x,   candidate->v_y,   candidate->v_z,
        candidate->mass
    };

    for(size_t t = 0; t < NUM_TABLES; t++){
        for(size_t i = 0; i < ref->N_stars; i++){

            float a = (float)ref_table[t][i];
            float b = (float)cand_table[t][i];

            if(isnan(a) || isnan(b) || isinf(a) || isinf(b))
                return false;

            _Float32 diff   = (_Float32)fabsf(a - b);
            _Float32 max_ab = (_Float32)fmaxf(fabsf(a), fabsf(b));
            _Float32 limit  = EPSILON_ABS + EPSILON_REL * max_ab;

            if(diff > limit)
                return false;

        }
    }

    return true;

}
#endif


static void cleanup_gpu_backends(void){
    for(size_t a = 0; a < NUM_ALGORITHMS; a++){
        if(ALGORITHMS[a].cleanup != nullptr){
            ALGORITHMS[a].cleanup();
        }
    }
}


static bool run_benchmark(
    int size_count,
    char* size_args[],
    int algo_count,
    char* algo_args[],
    uint64_t seed,
    const char* output_prefix
){

    if(size_count < 1)
    {
        fprintf(stderr, "ERROR: No Galaxy sizes provided.\n");
        return false;
    }

    bool selected[NUM_ALGORITHMS];
    if(!parse_algorithms(algo_count, algo_args, selected))
    {
        return false;
    }

    const char* prefix = (output_prefix != nullptr && output_prefix[0] != '\0')
        ? output_prefix
        : DEFAULT_OUTPUT_PREFIX;

    char passes_file[MAX_FILENAME_LEN];
    char summary_file[MAX_FILENAME_LEN];

    int passes_len  = snprintf(passes_file, sizeof(passes_file), "%s_passes.csv", prefix);
    int summary_len = snprintf(summary_file, sizeof(summary_file), "%s_summary.csv", prefix);

    if(passes_len < 0 || (size_t)passes_len >= sizeof(passes_file) ||
       summary_len < 0 || (size_t)summary_len >= sizeof(summary_file))
    {
        fprintf(stderr, "ERROR: Output file path is too long.\n");
        return false;
    }

    bool ok = false;
    uint32_t* sizes       = nullptr;
    StarData* datasets    = nullptr;
    int allocated_sets    = 0;
    FILE* passes_fp       = nullptr;
    FILE* summary_fp      = nullptr;
    double* run_times     = nullptr;
    #ifndef NDEBUG
    int8_t* pass_statuses = nullptr;
    #endif

    sizes = malloc((size_t)size_count * sizeof(uint32_t));
    if(sizes == nullptr)
    {
        fprintf(stderr, "ERROR: Memory allocation for sizes failed.\n");
        goto cleanup;
    }

    if(!parse_sizes(size_count, size_args, sizes))
        goto cleanup;

    uint32_t num_runs = DEFAULT_TEST_RUNS;
    #ifndef NDEBUG
        bool check_results = false;
        printf("[DEBUG] Enter number of test runs: ");
        if(scanf("%u", &num_runs) != 1 || num_runs == 0)
        {
            fprintf(stderr, "ERROR: Invalid number of test runs.\n");
            goto cleanup;
        }

        uint32_t check_choice = 0;
        printf("[DEBUG] Check results against basic_cpu? (1 = Yes, 0 = No): ");
        if(scanf("%u", &check_choice) != 1 || (check_choice != 0 && check_choice != 1))
        {
            fprintf(stderr, "ERROR: Invalid choice for result check.\n");
            goto cleanup;
        }

        check_results = (check_choice == 1);

        bool needs_ref = false;
        if(check_results)
        {
            for(size_t a = 1; a < NUM_ALGORITHMS; a++){
                if(selected[a])
                {
                    needs_ref = true;
                    break;
                }
            }
        }
    #endif

    datasets = calloc((size_t)size_count, sizeof(StarData));
    if(datasets == nullptr)
    {
        fprintf(stderr, "ERROR: Memory allocation for datasets failed.\n");
        goto cleanup;
    }

    for(int i = 0; i < size_count; i++){
        datasets[i].N_stars = sizes[i];
        printf("Generating random %u stars (%d/%d)...", datasets[i].N_stars, i + 1, size_count);
        fflush(stdout);

        if(!alloc_StarData(&datasets[i]))
        {
            fprintf(stderr, "ERROR: Allocation of StarData for size %u failed.\n", sizes[i]);
            goto cleanup;
        }
        allocated_sets = i + 1;

        fill_StarData(&datasets[i], seed);
        printf("done\n");
    }

    passes_fp = fopen(passes_file, "w");
    if(passes_fp == nullptr)
    {
        fprintf(stderr, "ERROR: Could not open '%s' for writing.\n", passes_file);
        goto cleanup;
    }

    summary_fp = fopen(summary_file, "w");
    if(summary_fp == nullptr)
    {
        fprintf(stderr, "ERROR: Could not open '%s' for writing.\n", summary_file);
        goto cleanup;
    }

    run_times = malloc(num_runs * sizeof(double));
    if(run_times == nullptr)
    {
        fprintf(stderr, "ERROR: Memory allocation for run_times failed.\n");
        goto cleanup;
    }

    #ifndef NDEBUG
    pass_statuses = malloc(num_runs * sizeof(int8_t));
    if(pass_statuses == nullptr)
    {
        fprintf(stderr, "ERROR: Memory allocation for pass_statuses failed.\n");
        goto cleanup;
    }
    #endif

    fprintf(passes_fp,  "Galaxy_Size,Algorithm,Pass,Time_s,Check_Status\n");
    fprintf(summary_fp, "Galaxy_Size,Algorithm,Runs,Average_Time_s,Std_Dev_s\n");

    for(int s = 0; s < size_count; s++){

        uint32_t current_size = datasets[s].N_stars;

        StarData work_data = {.N_stars = current_size};
        if(!alloc_StarData(&work_data))
        {
            fprintf(stderr, "ERROR: Alloc of working StarData failed.\n");
            goto cleanup;
        }

        #ifndef NDEBUG
        StarData ref_data = {.N_stars = current_size};
        if(needs_ref && !alloc_StarData(&ref_data))
        {
            fprintf(stderr, "ERROR: Alloc of reference StarData failed.\n");
            free_StarData(&work_data);
            goto cleanup;
        }
        #endif

        printf("\nRunning test on %u stars...\n", current_size);

        for(size_t a = 0; a < NUM_ALGORITHMS; a++){

            if(!selected[a])
                continue;

            const AlgorithmEntry* algo = &ALGORITHMS[a];

            /* Untimed warmup: initializes OpenMP pool / GPU context / JIT / clocks */
            if(algo->prepare != nullptr){
                algo->prepare(&datasets[s]);
                for(uint32_t w = 0; w < WARMUP_RUNS; w++){
                    algo->step(&work_data);
                }
                /* Reset GPU buffers back to exact initial state (reuses allocated VRAM) */
                algo->prepare(&datasets[s]);
            } else {
                copy_StarData(&work_data, &datasets[s]);
                for(uint32_t w = 0; w < WARMUP_RUNS; w++){
                    algo->step(&work_data);
                }
                copy_StarData(&work_data, &datasets[s]);
            }

            #ifndef NDEBUG
            if(check_results && algo->is_gpu){
                /* Keep host mass populated for verify_StarData() */
                copy_StarData(&work_data, &datasets[s]);
            }
            if(needs_ref && a > 0){
                copy_StarData(&ref_data, &datasets[s]);
            }
            #endif

            double sum_time   = 0.0;
            double last_print = omp_get_wtime();

            printf("Testing %-18s : 0/%u (0.0%%) done", algo->name, num_runs);
            fflush(stdout);

            for(uint32_t r = 0; r < num_runs; r++){

                double t0 = omp_get_wtime();
                algo->step(&work_data);
                double t1 = omp_get_wtime();

                double elapsed = t1 - t0;
                run_times[r] = elapsed;
                sum_time += elapsed;

                #ifndef NDEBUG
                if(check_results)
                {
                    bool passed = true;
                    if(a > 0)
                    {
                        if(algo->sync_to_host != nullptr){
                            algo->sync_to_host(&work_data);
                        }
                        single_core_basic(&ref_data);
                        passed = verify_StarData(&ref_data, &work_data);
                    }
                    pass_statuses[r] = passed ? 1 : -1;
                }
                else
                {
                    pass_statuses[r] = 0;
                }
                #endif

                /* Throttle terminal output so fast CPU/GPU loops suffer zero I/O jitter */
                if((t1 - last_print) >= PROGRESS_INTERVAL_S)
                {
                    uint32_t completed = r + 1;
                    double pct = ((double)completed / (double)num_runs) * 100.0;
                    printf("\rTesting %-18s : %u/%u (%.1f%%) done", algo->name, completed, num_runs, pct);
                    fflush(stdout);
                    last_print = t1;
                }

            }

            /* Single untimed sync after all passes complete (if not already synced in Debug) */
            if(algo->sync_to_host != nullptr){
                #ifndef NDEBUG
                if(!check_results)
                #endif
                {
                    algo->sync_to_host(&work_data);
                }
            }

            printf("\rTesting %-18s : %u/%u (100.0%%) done\n", algo->name, num_runs, num_runs);

            /* Flush buffered pass rows to CSV outside the timed loop */
            for(uint32_t r = 0; r < num_runs; r++){
                const char* status_str = "DISABLED";
                #ifndef NDEBUG
                if(pass_statuses[r] == 1)       status_str = "OK";
                else if(pass_statuses[r] == -1) status_str = "FAILED";
                #endif

                fprintf(passes_fp, "%u,%s,%u,%.9lf,%s\n",
                        current_size, algo->name, r + 1, run_times[r], status_str);
            }

            double avg_time     = sum_time / (double)num_runs;
            double variance_sum = 0.0;

            for(uint32_t r = 0; r < num_runs; r++){
                double diff = run_times[r] - avg_time;
                variance_sum += diff * diff;
            }

            double std_dev = (num_runs > 1) ? sqrt(variance_sum / (double)(num_runs - 1)) : 0.0;
            fprintf(summary_fp, "%u,%s,%u,%.9lf,%.9lf\n",
                    current_size, algo->name, num_runs, avg_time, std_dev);

        }

        #ifndef NDEBUG
        if(needs_ref)
            free_StarData(&ref_data);
        #endif

        free_StarData(&work_data);

    }

    ok = true;
    printf("\n\nBenchmark finished. Results written to '%s' and '%s'.\n", passes_file, summary_file);

cleanup:
    cleanup_gpu_backends();
    #ifndef NDEBUG
    free(pass_statuses);
    #endif
    free(run_times);
    if(summary_fp != nullptr) fclose(summary_fp);
    if(passes_fp  != nullptr) fclose(passes_fp);
    for(int i = 0; i < allocated_sets; i++){
        free_StarData(&datasets[i]);
    }
    free(datasets);
    free(sizes);

    return ok;

}


int main(int argc, char* argv[]){

    #ifndef NDEBUG
        printf("Current version: %s\n", APP_VERSION);
    #endif

    if(argc < 2)
    {
        print_usage(stderr, argv[0]);
        return 1;
    }

    bool list_algos = false;
    uint64_t seed = 0;
    const char* output_prefix = nullptr;
    int size_count = 0;
    int algo_count = 0;

    char** size_args = malloc((size_t)argc * sizeof(char*));
    char** algo_args = malloc((size_t)argc * sizeof(char*));
    if(size_args == nullptr || algo_args == nullptr)
    {
        fprintf(stderr, "ERROR: Memory allocation failed.\n");
        free(size_args);
        free(algo_args);
        return 1;
    }

    for(int i = 1; i < argc; i++){

        if(strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0)
        {
            print_usage(stdout, argv[0]);
            free(size_args);
            free(algo_args);
            return 0;
        }
        else if(strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--test") == 0)
        {
            /* Benchmark mode is now default; kept for CLI backwards compatibility. */
        }
        else if(strcmp(argv[i], "-l") == 0 || strcmp(argv[i], "--list-algos") == 0)
        {
            list_algos = true;
        }
        else if(strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0)
        {
            if(i + 1 >= argc)
            {
                fprintf(stderr, "ERROR: Missing seed value after '%s'.\n", argv[i]);
                free(size_args);
                free(algo_args);
                return 1;
            }

            if(!parse_seed(argv[++i], &seed))
            {
                fprintf(stderr, "ERROR: Invalid seed value '%s' (must be an integer > 0).\n", argv[i]);
                free(size_args);
                free(algo_args);
                return 1;
            }
        }
        else if(strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--algo") == 0)
        {
            if(i + 1 >= argc)
            {
                fprintf(stderr, "ERROR: Missing algorithm list after '%s'.\n", argv[i]);
                free(size_args);
                free(algo_args);
                return 1;
            }

            algo_args[algo_count++] = argv[++i];
        }
        else if(strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0)
        {
            if(i + 1 >= argc || argv[i + 1][0] == '\0')
            {
                fprintf(stderr, "ERROR: Missing output prefix after '%s'.\n", argv[i]);
                free(size_args);
                free(algo_args);
                return 1;
            }

            output_prefix = argv[++i];
        }
        else if(argv[i][0] == '-')
        {
            fprintf(stderr, "ERROR: Unknown option '%s'.\n", argv[i]);
            print_usage(stderr, argv[0]);
            free(size_args);
            free(algo_args);
            return 1;
        }
        else
        {
            size_args[size_count++] = argv[i];
        }

    }

    if(list_algos)
    {
        print_available_algorithms(stdout);
        free(size_args);
        free(algo_args);
        return 0;
    }

    bool ok = run_benchmark(size_count, size_args, algo_count, algo_args, seed, output_prefix);
    free(size_args);
    free(algo_args);

    return ok ? 0 : 1;

}
