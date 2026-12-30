# 双会话 KV 缓存隔离原型

两个租户使用相同的会话编号。缓存有两个逻辑槽和一个内存驻留槽，每块存放 4 KiB 的合成数据。插入第二块会把第一块换到进程独占的临时文件。

- **访问前校验**　目录检查块是否存活、代数以及租户与会话归属。合法换入时再校验文件记录头。
- **槽位复用**　释放一个槽后，同一所有者再次分配时得到新的代数。旧句柄无法读取内存中的替换块，也无法从文件恢复它。
- **测试结果**　三轮均通过。合法恢复逐字节相符，跨租户拒绝不改变换入次数或驻留位置，两线程并发读回各自的数据。

## Windows 运行

在 Visual Studio Developer PowerShell 中从仓库根目录运行。

```powershell
$src = (Resolve-Path kv-cache-isolation).Path
$build = (New-Item -ItemType Directory -Force artifacts/kv).FullName
Push-Location -LiteralPath $build
try {
    cl.exe /nologo /std:c++20 /EHsc /W4 /WX /O2 /utf-8 "$src/kv_cache.cpp" "$src/experiment.cpp" /Fe:kv_cache_experiment.exe
    if ($LASTEXITCODE -ne 0) { throw 'C++ build failed' }
    .\kv_cache_experiment.exe $build (Join-Path $build 'repeat.csv')
    if ($LASTEXITCODE -ne 0) { throw 'Experiment failed' }
} finally {
    Pop-Location
}
```

在 i7-14650HX 上，单独比较内存元数据时，身份校验的批次配对中位增量为 0.33–0.37 ns。带文件读写的恢复路径中位数为 12.0–13.7 µs，可命中 Windows 文件缓存。实验覆盖进程内接口与合成数据，真实服务的身份认证和设备级磁盘延迟属于其他测量范围。 [三轮原始计时](timings.csv)
