#include <iostream>
#include <vector>
#include <omp.h>
#include <cstdlib>
#include <ctime>
#include <random> // rand_r hatasını çözmek için eklenen tek kütüphane

// --- Monte Carlo Pi Kestirimi ---
double estimatePi(long int n) {
    long int count = 0;
    #pragma omp parallel
    {
        // rand_r yerine standart C++ rastgele sayı üreticisi (thread-safe)
        std::mt19937 gen(time(NULL) ^ omp_get_thread_num());
        std::uniform_real_distribution<double> dis(0.0, 1.0);

        #pragma omp for reduction(+:count)
        for (long int i = 0; i < n; i++) {
            double x = dis(gen);
            double y = dis(gen);
            if (x * x + y * y <= 1.0) count++;
        }
    }
    return 4.0 * (double)count / n;
}


// --- Paralel Quicksort ---
void swap(int* a, int* b) {
    int t = *a; *a = *b; *b = t;
}


int partition(std::vector<int>& arr, int low, int high) {
    int pivot = arr[high];
    int i = (low - 1);
    for (int j = low; j < high; j++) {
        if (arr[j] < pivot) {
            i++; swap(&arr[i], &arr[j]);
        }
    }
    swap(&arr[i + 1], &arr[high]);
    return i + 1;
}


void quickSortParallel(std::vector<int>& arr, int low, int high, int depth) {
    if (low < high) {
        int pi = partition(arr, low, high);
        
        // Çok küçük dizilerde paralel görev yaratmak maliyetlidir (cut-off)
        if (depth < 4) {
            #pragma omp task shared(arr)
            quickSortParallel(arr, low, pi - 1, depth + 1);
            
            #pragma omp task shared(arr)
            quickSortParallel(arr, pi + 1, high, depth + 1);
        } else {
            quickSortParallel(arr, low, pi - 1, depth + 1);
            quickSortParallel(arr, pi + 1, high, depth + 1);
        }
    }
}


int main() {
    // Pi Kestirimi Deneyi
    long int points = 100000000;
    double start = omp_get_wtime();
    double pi = estimatePi(points);
    double end = omp_get_wtime();
    std::cout << "Tahmini Pi: " << pi << " (Sure: " << end - start << "s)" << std::endl;


    // Quicksort Deneyi
    int n = 1000000;
    std::vector<int> data(n);
    for(int i=0; i<n; i++) data[i] = rand() % n;


    start = omp_get_wtime();
    #pragma omp parallel
    {
        #pragma omp single // Sadece bir thread görevleri başlatır
        quickSortParallel(data, 0, n - 1, 0);
    }
    end = omp_get_wtime();
    std::cout << "Milyon eleman siralama suresi: " << end - start << "s" << std::endl;


    return 0;
}