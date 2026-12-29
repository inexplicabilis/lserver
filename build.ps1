param(
    [switch]$Portable
)

$ErrorActionPreference = "Stop"

$srcs = @(
    "src/main.c",
    "src/ls_pool.c",
    "src/ls_gguf.c",
    "src/ls_kernels.c",
    "src/ls_graph.c",
    "src/ls_tokenizer.c",
    "src/ls_sampler.c",
    "src/ls_json.c",
    "src/ls_server.c"
)

$flags = @("-std=c11", "-O3", "-Wall", "-Wextra", "-Wno-unused-function")
if (-not $Portable) {
    $flags += @("-march=native", "-ffast-math", "-funroll-loops")
}

Write-Host "[lserver] Building lserver.exe with gcc..."
& gcc @flags @srcs -o lserver.exe -lws2_32 -lm
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
Write-Host "[lserver] Built lserver.exe successfully!"
