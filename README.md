[English](README.en.md) · [下载 Windows x64 便携版](https://github.com/Tpare123/ChemScanQuill/releases/latest) · [快速上手](#start) · [反馈问题](https://github.com/Tpare123/ChemScanQuill/issues)

# <img src="docs/example/logo.png" width="44" alt="ChemScanQuill 图标"> ChemScanQuill · 化学结构式图片转可编辑 CDXML

![Windows x64](https://img.shields.io/badge/Windows-x64-176174) ![版本](https://img.shields.io/badge/release-v0.17.1-00796b) [![MIT](https://img.shields.io/badge/license-MIT-355668)](LICENSE)

**从论文里截到一个分子，想在 ChemDraw 里改一个取代基？** 把截图粘贴进 ChemScanQuill，点“确定并识别”。程序在 Windows 本机把图片转成带有原子和键的 CDXML，安装了 ChemDraw 时可直接打开校对。适合需要反复整理文献结构式的学生和研究人员。

| 原始输入 PNG | 导出 CDXML 回读后重绘 |
| :---: | :---: |
| ![阿司匹林输入结构式](docs/example/input.png) | ![从实际 CDXML 解析并绘制的结构](docs/example/output.png) |

[下载样例原图](docs/example/input.png) · [查看可编辑 CDXML](docs/example/output.cdxml)

示例由 RDKit 生成，使用随包 CPU 引擎识别，未调用 AI。将成品重新解析后得到 13 个原子、13 条键，规范 SMILES 为 `CC(=O)Oc1ccccc1C(=O)O`。右图是回读后的绘图，不是 ChemDraw 截屏。此例演示文件可以复查，不能代表复杂结构的识别率。

## 我需要哪种工具？

| 任务 | 建议 |
| --- | --- |
| 只想把原图放进笔记 | 系统截图就够了，能保留所有像素。 |
| 想在 Windows 批量处理截图、粘贴图片，再逐项编辑 | 用 ChemScanQuill。自带本地模型和 Python，无需配置训练环境。 |
| 编写 Python 流程提取分子图或 SMILES | 看 [MolScribe](https://github.com/thomas0809/MolScribe) 的图预测接口或 [DECIMER](https://github.com/Kohulan/DECIMER-Image_Transformer)。 |
| 手头已有结构源文件或 SMILES | 直接使用支持该格式的化学编辑器，省去图片识别的误差。 |

## 安装与校验

1. 从 [正式发布页](https://github.com/Tpare123/ChemScanQuill/releases/latest) 下载名称以 **win-x64.zip** 结尾的便携包和 `SHA256SUMS.txt`。GitHub 自动生成的 Source code 压缩包不带模型和 Python。
2. 建议 Windows 10/11 x64、8 GB 以上内存、至少 5 GB 磁盘空间、.NET Framework 4.8 及 [Visual C++ x64 运行库](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)。压缩包约 1.3 GB，CPU 即可。复杂或多图任务会占用更多内存。未提供 Android、macOS 或 Linux 版。
3. 在下载目录打开 PowerShell，执行下方命令，比对输出和发布页校验文件。可执行程序未签名。摘要可核验下载一致性，请同时确认发布者和仓库地址，不要关闭系统防护。
4. 完整解压到较短的可写目录，双击 `app/ChemScanQuill.exe`。保留 XAML、图标和 runtime 的相对位置。ChemDraw 需自行安装并授权，未安装也可导出。

~~~powershell
Get-FileHash .\ChemScanQuill-0.17.1-win-x64.zip -Algorithm SHA256
~~~

<a id="start"></a>
## 从第一张图到可编辑文件

1. **导入**。选择一张或多张本地图片，拖入文件，或反复按 Ctrl+V 粘贴。按 F2 框选屏幕。连续截图时按 Esc 或右键退出，已选图片仍在列表中。搭配[拾影](https://github.com/Tpare123/Shiying)时，在主窗口绑定其粘贴目标即可。
2. **整理**。裁剪掉页眉、图注和其他不相关区域，保留楔键、角标、电荷与条件。裁剪只影响列表中的图片。单个分子用默认模式，分开的多个分子可选“一图多结构”。“合并文件”把多个结果放在同一页。
3. **识别**。保持“AI 辅助”关闭即可离线识别。选择“存储位置”，点“确定并识别”。每批创建独立子目录。点击卡片预览，或通过“查看结果”找到文件。
4. **校对**。在 ChemDraw 中检查原子标签、键级、构型和缩写。需要时固定 ChemDraw 版本或指定可执行文件。请保留原图，特别是需要引用结构或据此开展实验时。

## 反应式、文字与机理图

选择“反应图与文字”后每张图单独处理，尝试重建分区、分子、条件、上下标、直箭头和弧形箭头。程序同时保存分区校对图和文字记录，方便在 ChemDraw 中对照原图补画。**此模式为实验性辅助功能**。复杂交叠、金属配位、电子点、半箭头、桥联和多步关系容易出错。橙色轮廓可能只剩可移动线条，不含真实原子或化学键。图形相似也不能说明机理正确。

| 文件 | 含义 |
| --- | --- |
| `.cdxml` | 优先使用的编辑底稿。核对立体信息和反应步骤后另存。 |
| `.sdf` | 部分结构在 CDXML 导出失败时使用的备用格式，未必保留版式。 |
| `.review.png`、`.json`、`.txt` | 反应图分区、对象信息、文字或复核记录，可能包含原图和原文件名。 |
| `.ai.json` | 启用 AI 时按原图保存的终审报告。修改成品后原评分失效。 |

## 可选 AI 辅助与隐私

默认不提交识别图片。需要 AI 时，在右上角选择 Codex、DeepSeek Harness 或 Antigravity 的本机命令行程序，也可使用支持图像的 OpenAI、DeepSeek 或兼容 Chat Completions 的接口。CLI 需要自己登录、支持读图且具备相应权限。打开桌面客户端不保证能用订阅，API 可能独立计费。不同模型与 CLI 版本兼容性有差异，未逐项联网验证。

只接受通过 Windows 签名和发布者校验的官方 EXE，不直接运行 npm 脚本。Codex 还须通过 ChatGPT 登录检查。DeepSeek Harness 可使用已注册的桌面安装，其 headless 模式可能通过 API 扣除充值余额。Antigravity 需要独立的 agy.exe。每批分别确认图片外发和计费风险，默认拒绝。登录成功不保证免费。只接受订阅内用量时，请关闭 AI 辅助。每轮可能调用模型多次。遇到授权、兼容性、网络或计费错误时停止后续 AI 提交，保留本地识别。请在原客户端核对结果后再决定是否重试。

每张图最多启动两轮校对。第一次让 AI 结合原图和本地初稿建议修正，程序检查后再导出。第二次让 AI 对照原图与成品回读结果，列出匹配度、置信等级、分歧和不确定区域。点卡片可看详情。匹配度是 AI 估计值，不能当作化学准确概率。未完成终审时显示“未评估”。服务故障时保留可用的本地或已导出结果。

**未公开论文、受保密限制的图片请保持本地模式。** 使用 AI 前核对目标和发送权限。第三方工具可自行保留记录。详见[隐私说明](docs/PRIVACY.md)。

## 数据、更新与卸载

- “存储位置”分别设置识别结果与临时目录。更改后旧文件留在原处。配置优先保存在程序旁的用户数据目录；安装位置不合适时优先选可写非系统盘。详见[目录说明](docs/目录说明.txt)。
- 点右上角章鱼猫图标，选择“检查更新”。仅在手动触发时访问 GitHub 正式版接口，检查 Windows x64 附件。核对版本和 SHA-256 后在浏览器下载。不会自动执行安装包。
- 升级前备份成果和配置。关闭旧版，在新目录解压，按需复制自己账户的用户数据目录，确认结果路径后再处理旧版。卸载时仅删除不再需要的程序目录，保留外部成果。

![项目与更新窗口，显示作者、GitHub 入口和检查更新按钮](docs/example/project.png)

## 常见问题

**为什么打不开或者提示缺少模型？** 确认下载的是发布附件，完整解压后启动；检查运行库、可用内存、路径长度和安全软件记录。源代码包不包含引擎依赖。

**小字、手性或稠环错了怎么办？** 从原始 PDF 高倍率重新截图，避免二次压缩，按单个结构或步骤裁剪。对照楔线、虚线、双键构型和 R 基位置。必要时手动画回。

**识别很慢或内存不足怎么办？** 首次加载模型需要时间。减少每批图片数量，缩小无关空白，先在纯本地模式测试单图。

**GitHub 更新检查失败怎么办？** 网络、代理、访问频率限制或缺少匹配的附件都会影响查询。稍后重试，或直接打开[发布记录](https://github.com/Tpare123/ChemScanQuill/releases)。

## 构建、贡献与许可

见[开发与测试](docs/BUILD.md)、[更新日志](CHANGELOG.md)和[第三方声明](docs/第三方组件.txt)。欢迎通过 [Issues](https://github.com/Tpare123/ChemScanQuill/issues) 提供可公开的最小复现图、预期结构、实际结果、系统及版本，提交前去除个人路径和保密数据。安全问题见[安全说明](SECURITY.md)。

制作与维护 [Tpare123](https://github.com/Tpare123)，使用 OpenAI Codex 辅助编程、测试及撰写文档。[个人软件目录](https://tpare123.github.io/#research)。原创部分按 [MIT](LICENSE) 许可。第三方模型、代码与图标遵循各自许可。感谢 MolScribe、OCSRGlyph、MolSight、MolGrapher、RapidOCR、RDKit、Indigo 等项目。ChemDraw、GitHub 及其他商标归相应权利人所有，本项目与其无官方隶属关系。
