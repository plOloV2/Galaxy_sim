#include <omp.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "backend.h"
#include "version.h"
#include "star_data.h"

bool run_test_mode(
    int size_count,
    char* size_args[],
    int algo_count,
    char* algo_args[],
    uint64_t seed,
    const char* output_prefix
);
void print_available_algorithms(FILE* stream);

StarData Galaxy;

static bool parse_seed(const char* arg, uint64_t* out_seed){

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

int main(int argc, char* argv[]){

    #ifndef NDEBUG
        printf("Current version: %s\n", APP_VERSION);
    #endif

    bool test_mode = false;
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

        if(strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--test") == 0)
        {
            test_mode = true;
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

    if(test_mode)
    {
        bool ok = run_test_mode(size_count, size_args, algo_count, algo_args, seed, output_prefix);
        free(size_args);
        free(algo_args);

        if(!ok)
        {
            fprintf(stderr, "ERROR: Test mode execution failed.\n");
            return 1;
        }

        return 0;
    }
    else
    {
        if(algo_count > 0)
        {
            fprintf(stderr, "ERROR: Option -a/--algo requires -t/--test.\n");
            free(size_args);
            free(algo_args);
            return 1;
        }

        if(output_prefix != nullptr)
        {
            fprintf(stderr, "ERROR: Option -o/--output requires -t/--test.\n");
            free(size_args);
            free(algo_args);
            return 1;
        }

        if(size_count > 0)
        {
            fprintf(stderr, "ERROR: Unexpected argument '%s' without -t/--test.\n", size_args[0]);
            free(size_args);
            free(algo_args);
            return 1;
        }
    }

    free(size_args);
    free(algo_args);

    printf("How big should the Galaxy be?\n");

    scanf("%u", &Galaxy.N_stars);

    printf("Generating random %u stars...", Galaxy.N_stars);

    if(!alloc_StarData(&Galaxy))
    {
        fprintf(stderr, "Allocation falied\n");
    }
    #ifndef NDEBUG
        printf("\nAlloc done.");
    #endif

    #ifndef NDEBUG
        if(seed != 0)
        {
            printf("Using user seed: %zu\n", seed);
        }
    #endif
    fill_StarData(&Galaxy, seed);

    printf("done\n\nWhich algorithm would you like to run:\n");
    printf("1. Single thread (basic)\n");
    printf("2. Single thread (naive)\n");
    printf("3. Single thread SIMD\n");
    printf("4. Multi thread (basic)\n");
    printf("5. Multi thread (naive)\n");
    printf("6. Multi thread SIMD\n");
    printf("7. GPU CUDA\n");

    #ifdef OPENMP_GPU
        printf("8. GPU OpenMP (%s)\n", OPEN_MP_VENDOR);
    #endif

    printf("Your choice: ");

    uint32_t choice = 0;
    scanf("%u", &choice);


    void (*calculate)(StarData*) = &multi_core_basic;

    switch(choice){
        case 1:
            printf("\nYou have choosen Single threaded (basic) version.\n");
            calculate = &single_core_basic;
            break;

        case 2:
            printf("\nYou have choosen Single threaded (naive) version.\n");
            calculate = &single_core_naive;
            break;

        case 3:
            printf("\nYou have choosen Single threaded with SIMD version.\n");
            calculate = &single_core_simd;
            break;

        case 4:
            printf("\nYou have choosen Multi threaded (basic) version.\n");
            calculate = &multi_core_basic;
            break;

        case 5:
            printf("\nYou have choosen Multi threaded (naive) version.\n");
            calculate = &multi_core_naive;
            break;

        case 6:
            printf("\nYou have choosen Multi threaded with SIMD version.\n");
            calculate = &multi_core_simd;
            break;

        case 7:
            #ifdef CUDA_GPU
                printf("\nYou have choosen GPU CUDA version.\n");
                calculate = &gpu_cuda;
            #else
                fprintf(stderr, "ERROR: Not implemented yet, running single thread version.");
            #endif
            // calculate = &single_core_simd;
            break;

        #ifdef OPENMP_GPU
        case 8:
            printf("\nYou have choosen OpenMP GPU version (%s).\n", OPEN_MP_VENDOR);
            calculate = &gpu_openmp;
            break;
        #endif

        default:
            fprintf(stderr, "ERROR: Incorect option choosen, closing program...");
            return 1;

    }


    bool stop = false;
    double time;

    while(!stop){

        time = omp_get_wtime();

        calculate(&Galaxy);

        time = omp_get_wtime() - time;

        if(time < 1.0)
        {
            printf("Calculations took: %.3lfms.\n", time*1000);
        } else
        {
            printf("Calculations took: %.3lfs.\n", time);
        }

        fflush(stdout);

    }

    return 0;

}
