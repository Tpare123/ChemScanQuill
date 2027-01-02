[简体中文](README.md) · [Windows x64 download](https://github.com/Tpare123/ChemScanQuill/releases/latest) · [Quick start](#start) · [Report a problem](https://github.com/Tpare123/ChemScanQuill/issues)

# <img src="docs/example/logo.png" width="44" alt="ChemScanQuill logo"> ChemScanQuill · Chemical structure images to editable CDXML

![Windows x64](https://img.shields.io/badge/Windows-x64-176174) ![Release](https://img.shields.io/badge/release-v0.17.1-00796b) [![MIT](https://img.shields.io/badge/license-MIT-355668)](LICENSE)

**Need to change one substituent in a structure from a paper?** Paste a screenshot, run local optical chemical structure recognition (OCSR) and open the resulting atoms and bonds in ChemDraw. ChemScanQuill is a Windows desktop tool for students and researchers preparing editable drafts from figures.

| Input PNG | Redrawn from the exported CDXML |
| :---: | :---: |
| ![Input drawing of aspirin](docs/example/input.png) | ![Aspirin reconstructed from the exported CDXML](docs/example/output.png) |

[Try the input](docs/example/input.png) · [Inspect the actual CDXML](docs/example/output.cdxml)

The example uses an RDKit-generated input and local CPU inference with AI assistance disabled. Reading the output back gives 13 atoms, 13 bonds and canonical SMILES `CC(=O)Oc1ccccc1C(=O)O`. The second image is an RDKit depiction, not a screenshot of ChemDraw. This one example demonstrates a reproducible check. It does not measure performance on complex figures.

## Which workflow fits?

| Goal | Suggested approach |
| --- | --- |
| Save a figure in notes | Use a screenshot to preserve the pixels. |
| Process multiple screenshots on Windows and edit individual structures | ChemScanQuill bundles the CPU models and Python runtime and can launch ChemDraw. |
| Build a Python pipeline for graph or SMILES extraction | Try [MolScribe](https://github.com/thomas0809/MolScribe) or [DECIMER](https://github.com/Kohulan/DECIMER-Image_Transformer). |
| You already have a structure file or SMILES | Import it directly into a compatible editor to avoid recognition errors. |

## Install and verify

1. Download the **win-x64.zip** asset and `SHA256SUMS.txt` from [Releases](https://github.com/Tpare123/ChemScanQuill/releases/latest). The automatic source archives omit Python and model weights.
2. Recommended environment — x64 Windows 10 or 11, at least 8 GB RAM, 5 GB free space, .NET Framework 4.8 and the [Visual C++ x64 runtime](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist). The archive is about 1.3 GB. CPU inference works without CUDA. Complex batches need more memory. No Android, macOS or Linux edition is provided.
3. In PowerShell, compare the hash below with the published checksum. This is an unsigned portable build. Verify the account and repository independently and keep OS protections enabled.
4. Extract the entire package to a short writable path. Run `app/ChemScanQuill.exe`. Keep XAML files, the icon and runtime together. ChemDraw is separately licensed and needed only for editing with ChemDraw.

~~~powershell
Get-FileHash .\ChemScanQuill-0.17.1-win-x64.zip -Algorithm SHA256
~~~

<a id="start"></a>
## First conversion

The interface is in Simplified Chinese.

1. **Import.** Select one or more files, drag them in or press Ctrl+V repeatedly. Press F2 to capture a rectangle. Esc or right-click exits continuous capture. With [Shiying](https://github.com/Tpare123/Shiying), bind the main window as the paste target.
2. **Crop.** Keep charges, wedges, labels and conditions. Remove nearby text and unrelated figures. Cropping changes only the queued copy. Use the defaults for a single molecule, 一图多结构 for separated structures or 合并文件 to combine outputs.
3. **Recognize.** Leave AI 辅助 unchecked to work locally. Select 存储位置 for output and temporary locations, then 确定并识别 to start. Each batch gets its own directory. Click a card to compare the preview or 查看结果 to browse files.
4. **Review.** Check atom labels, bond orders, stereochemistry and abbreviations. Enable 自动打开 ChemDraw to open results with a detected installation, select a version or browse for the executable. Keep the source image.

## Reaction schemes, captions and mechanisms

反应图与文字 processes each image separately. It attempts to reconstruct structures, labels, super/subscripts, reaction conditions and straight or curved arrows. The annotated source helps locate uncertain regions. **This mode is experimental.** Overlapping structures, metal complexes, electrons, fishhooks, bridging groups and step assignments need human review. Orange outlines may contain only movable graphics with no chemical bonds. Visual similarity does not establish a correct mechanism.

| File | Purpose |
| --- | --- |
| `.cdxml` | Editable draft. Check stereochemistry and reaction links before saving a new copy. |
| `.sdf` | Fallback for some failed exports. Layout can change. |
| `.review.png`, `.json`, `.txt` | Regions, objects, text or diagnostics. May include the original image and filenames. |
| `.ai.json` | Optional review for the exported version of each input. Editing the file invalidates the score. |

## Optional AI assistance and privacy

The local workflow does not submit recognition images. AI 设置 offers Codex, DeepSeek Harness or Antigravity CLI, plus OpenAI, DeepSeek and custom vision-capable Chat Completions endpoints. CLI tools need their own login and image permissions. An open desktop client does not guarantee subscription access. API billing can be separate. Not all provider and CLI combinations have been tested live.

Only signed Windows executables from the expected publishers are supported. Bare npm scripts are not launched. Codex requires a verifiable ChatGPT login. The registered DeepSeek Harness desktop client can run headless, which may spend prepaid API credits. Antigravity needs the separate agy.exe. Image sharing and potential charges require separate confirmation for each batch. Declining is the default. Login does not guarantee free use. For a strict no-charge workflow leave AI off. Each pass may involve multiple model requests. On provider, authorization or compatibility failure the app stops further AI submissions and keeps local results. Check the client before retrying.

The app can start two review passes per image. First, AI suggests corrections based on the original and the local draft. Local checks constrain changes. Second, AI compares the original with the exported content read back from disk. Click the result to see locations, disagreements and uncertainty. Match and confidence are model estimates, not calibrated accuracy. 未评估 means no valid final score. If a service fails, available local or already exported results are retained.

Keep confidential material in local mode. Check the destination and permissions before sending. Third-party tools can retain their own logs. See [privacy](docs/PRIVACY.md).

## Storage, updates and removal

- 存储位置 changes future result and temporary paths independently. Existing files stay in place. Settings normally live next to the application in 用户数据, with a writable non-system disk preferred for fallback. See the [folder guide in Chinese](docs/目录说明.txt).
- Open the Octocat button and click 检查更新 for a manual stable release check. Verify the Windows asset and digest on GitHub. Updates never execute automatically.
- Back up settings and outputs, close the app, extract the next release into a new folder and copy your user data if needed. Confirm paths before retiring the old version. To uninstall, remove only the application files you no longer need.

![Project and update window with maintainer, GitHub and check button](docs/example/project.png)

## FAQ

**Missing model or runtime?** Use the complete release ZIP, not the source archive. Check extraction, path length, available memory, runtime dependencies and security software logs.

**Wrong stereocentres or tiny labels?** Capture a higher-resolution crop directly from the paper. Isolate individual steps and check dashed wedges, E/Z geometry and R groups manually.

**Slow first run?** Loading models takes time. Reduce batch size, crop excess space and test a single local image first.

**Update query failed?** Check network access and proxy settings. Wait after rate limits or use [release history](https://github.com/Tpare123/ChemScanQuill/releases).

## Build and contribute

[Build and test](docs/BUILD.md) · [Changes](CHANGELOG.md) · [Third-party components](docs/第三方组件.txt) · [Security](SECURITY.md)

Please provide a minimal shareable example, expected structure, actual result, OS and release number in [Issues](https://github.com/Tpare123/ChemScanQuill/issues). Remove private paths and confidential content first.

Created and maintained by [Tpare123](https://github.com/Tpare123), with OpenAI Codex assistance for implementation, testing and documentation. [Software catalog](https://tpare123.github.io/en/#research). Original code is [MIT licensed](LICENSE). Third-party code, models and icons retain their own licenses. Thanks to MolScribe, OCSRGlyph, MolSight, MolGrapher, RapidOCR, RDKit and Indigo. ChemDraw, GitHub and other marks belong to their owners. This is an independent project.
