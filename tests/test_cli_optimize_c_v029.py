import json
import pathlib
import subprocess
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]

def test_cli_optimize_c_end_to_end_with_c_client(tmp_path):
    in_c = tmp_path / "pipeline.c"
    in_c.write_text("""
#include <stdint.h>
#include <stddef.h>

void kernel_c(const uint64_t * restrict x, const uint64_t * restrict y, const uint64_t * restrict z, uint64_t * restrict out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint64_t mba = (((x[i] ^ y[i]) * z[i]) + (2ULL * ((x[i] & y[i]) * z[i]))) - (y[i] * z[i]);
        uint64_t maj = ((x[i] & y[i]) ^ (x[i] & z[i])) ^ (y[i] & z[i]);
        out[i] = (x[i] < y[i]) ? mba : maj;
    }
}
""")
    out_so = tmp_path / "kernel.so"
    proc = subprocess.run(
        ["bash", str(ROOT / "superoptc"), "optimize-c", str(in_c), "--func", "kernel_c", "-o", str(out_so)],
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout)
    assert res["verdict"] == "PASS"
    assert out_so.is_file()
    out_hdr = tmp_path / "kernel.h"
    out_cert = tmp_path / "kernel.so.cert.json"
    assert out_hdr.is_file()
    assert out_cert.is_file()

    cert = json.loads(out_cert.read_text())
    assert cert["z3_proof"]["verdict"] == "PASS"
    assert cert["output_so_sha256"] == res["output_so_sha256"]

    # Compile and execute a standalone C client including generated kernel.h
    client_c = tmp_path / "client.c"
    client_exe = tmp_path / "client"
    client_c.write_text("""
#include <stdio.h>
#include <stdint.h>
#include "kernel.h"

int main(void) {
    uint64_t x[4] = {10, 50, 7, 100};
    uint64_t y[4] = {20, 30, 7, 200};
    uint64_t z[4] = {3,  5,  9, 11};
    uint64_t out[4] = {0, 0, 0, 0};

    superopt_memref1d_u64_t mx = superopt_wrap_u64(x, 4);
    superopt_memref1d_u64_t my = superopt_wrap_u64(y, 4);
    superopt_memref1d_u64_t mz = superopt_wrap_u64(z, 4);
    superopt_memref1d_u64_t mo = superopt_wrap_u64(out, 4);

    _mlir_ciface_kernel(&mx, &my, &mz, &mo);

    for (int i = 0; i < 4; ++i) {
        uint64_t exp = (x[i] < y[i]) ? (x[i] * z[i]) : ((x[i] & y[i]) ^ (x[i] & z[i]) ^ (y[i] & z[i]));
        if (out[i] != exp) {
            fprintf(stderr, "MISMATCH at %d: got %llu expected %llu\\n", i, (unsigned long long)out[i], (unsigned long long)exp);
            return 1;
        }
    }
    printf("C_CLIENT_VERIFIED_OK\\n");
    return 0;
}
""")
    subprocess.run(
        ["clang-22", "-O2", "-I", str(tmp_path), str(client_c), str(out_so), f"-Wl,-rpath,{tmp_path}", "-o", str(client_exe)],
        check=True,
    )
    run_client = subprocess.run([str(client_exe)], capture_output=True, text=True, check=True)
    assert "C_CLIENT_VERIFIED_OK" in run_client.stdout
