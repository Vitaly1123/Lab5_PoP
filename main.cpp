#include <iostream>
#include <omp.h>
#include <iomanip>
#include <string>

using namespace std;

const int ROWS = 20000;
const int COLS = 20000;

int** arr;

void init_arr() {
    arr = new int* [ROWS];
    for (int i = 0; i < ROWS; i++) {
        arr[i] = new int[COLS];
        for (int j = 0; j < COLS; j++) {
            arr[i][j] = i + j;
        }
    }
    for (int j = 0; j < COLS; j++) {
        arr[ROWS / 2][j] = -100;
    }
}

// Функція для виводу одного рядка таблиці
void safe_print(int threads, string task, string result, double time) {
    #pragma omp critical
    {
        cout << "| " << left << setw(8)  << threads 
             << "| " << setw(15) << task 
             << "| " << setw(20) << result 
             << "| " << fixed << setprecision(4) << setw(10) << time << "s |" << endl;
    }
}

void total_sum(int num_threads) {
    long long sum = 0;
    double t1 = omp_get_wtime();

    #pragma omp parallel for reduction(+:sum) num_threads(num_threads)
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS; j++) {
            sum += arr[i][j];
        }
    }

    double t2 = omp_get_wtime();
    safe_print(num_threads, "Total Sum", to_string(sum), t2 - t1);
}

void min_row(int num_threads) {
    int min_row_index = 0;
    long long global_min = LLONG_MAX;

    double t1 = omp_get_wtime();

    #pragma omp parallel num_threads(num_threads)
    {
        long long local_min = LLONG_MAX;
        int local_row = -1;

        #pragma omp for
        for (int i = 0; i < ROWS; i++) {
            long long row_sum = 0;
            for (int j = 0; j < COLS; j++) {
                row_sum += arr[i][j];
            }

            if (row_sum < local_min) {
                local_min = row_sum;
                local_row = i;
            }
        }

        #pragma omp critical
        {
            if (local_min < global_min) {
                global_min = local_min;
                min_row_index = local_row;
            }
        }
    }

    double t2 = omp_get_wtime();
    string res = "Row " + to_string(min_row_index);
    safe_print(num_threads, "Min Row", res, t2 - t1);
}

int main() {
    init_arr();
    omp_set_nested(1);

    cout << "\n" << string(62, '=') << endl;
    cout << "| " << left << setw(8)  << "Threads" 
         << "| " << setw(15) << "Task Name" 
         << "| " << setw(20) << "Result Value" 
         << "| " << setw(11) << "Exec Time" << " |" << endl;
    cout << string(62, '=') << endl;

    double start_total = omp_get_wtime();

    #pragma omp parallel sections
    {
        #pragma omp section
        {
            int counts[] = {1, 2, 4, 8, 16};
            for(int t : counts) total_sum(t);
        }

        #pragma omp section
        {
            int counts[] = {1, 2, 4, 8, 16};
            for(int t : counts) min_row(t);
        }
    }

    double end_total = omp_get_wtime();

    cout << string(62, '=') << endl;
    cout << "  TOTAL RUNTIME: " << fixed << setprecision(4) << end_total - start_total << " seconds" << endl;
    cout << string(62, '=') << endl;

    return 0;
} 