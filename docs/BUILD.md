# 开发与测试 / Build and test

## Windows x64

With the matching runtime installed, run `.\app\runtime\python.exe -B -X utf8 tests\guard_test.py` for offline consent, timeout, CLI compatibility and diagnostic tests.

此仓库提供桌面界面、更新逻辑、识别流水线和推理适配代码。为避免重复分发大型权重，源码包不含 Python 解释器、二进制依赖及模型文件。开发者请从相同版本的正式附件取得运行环境。不要用来源不明的 PyTorch 模型替换权重。

This repository contains the desktop UI, update client, recognition pipeline and inference adapters. The source archive alone cannot run inference. Use the matching release for the embedded Python environment, native libraries and weights. Do not load untrusted checkpoints.

1. 在 Windows x64 检出本仓库，准备 .NET Framework 4.8、Windows 元数据和 PowerShell。无需管理员权限。请在工作副本中构建，避免覆盖正在使用的程序。
2. Download the [v0.17.1 ZIP](https://github.com/Tpare123/ChemScanQuill/releases/tag/v0.17.1). Compare its SHA-256 with SHA256SUMS.txt. Extract it, then copy its **app/runtime** into the checkout as **app/runtime**. The script copies the source adapters on top and compiles both executables. To compile only the launcher and run offline update tests, skip the runtime copy.
3. From the repository root run the following commands. They do not install dependencies or contact AI services.

~~~powershell
.\scripts\build.ps1
.\scripts\test.ps1
.\app\ChemScanQuill.exe
~~~

- `src/windows` — WPF launcher, Windows OCR helper, ChemDraw locator and release checker. The executable loads adjacent XAML files at runtime.
- `src/engine` — CPU pipeline. `scan.py` handles molecular input and export, `scheme.py` organizes figures, `vision.py` and `fusion.py` handle optional assistance.
- `tests/UpdateTests.cs` — test a stable release fixture, unexpected origins, malformed tags, missing/incorrect digests, target platform, update status and backoff. The script also parses all XAML and renders the project panel offscreen. After the release is public, run `.\app\UpdateTests.exe live` to query the actual latest release twice. Its version assertion applies only while this checkout matches latest.
- 手工验收可使用 [示例图](example/input.png)。关闭 AI、合并和自动打开，单张识别后将 CDXML 与 [回读样例](example/output.cdxml) 对比。启用反应图模式时应另行检查原图分区、箭头方向、条件和上下标。不要把本机复核记录提交到仓库。

## Distribution boundary / 分发边界

The matching release bundles Python 3.12 x64, torch 2.6 CPU, RDKit 2025.9.3, Indigo 1.49, NumPy 1.26, OpenCV, Windows OCR integration and model-specific adaptations. It is not a reproducible training pipeline. Inference weights can differ from the original training checkpoints after removal of training state. Read the [component notices](第三方组件.txt) and the notices in [quill](../src/engine/quill/NOTICE.txt), [grapher](../src/engine/grapher/NOTICE.txt) and [ocr_cpu](../src/engine/ocr_cpu/NOTICE.txt). The Octocat glyph is [GitHub Octicons](https://github.com/primer/octicons/blob/29e4a4b83fd280f6bb05ac903e5ea36aa80001b7/icons/mark-github-24.svg), [MIT](../licenses/Octicons.txt).

发布前仅从干净构建目录及经审核的运行库清单打包，勿上传测试程序、配置、个人文件、路径记录、凭据、缓存、模型下载记录、日志或备份。每次发布应重新核验版本、第三方许可、正式版附件名、GitHub digest 及升级后的设置保留。
