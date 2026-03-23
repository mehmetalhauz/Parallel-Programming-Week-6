__global__ void grid_sync_kernel() {
    cg::grid_group grid = cg::this_grid();
    //Tüm bloklar bu noktaya gelene kadar bekler
    grid.sync();
}