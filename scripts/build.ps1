# Run in a source checkout with Windows PowerShell or pwsh.
$ErrorActionPreference='Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
New-Item -ItemType Directory app\runtime,app\licenses -Force | Out-Null
Copy-Item src\windows\*.xaml,assets/ChemScanQuill.ico,docs/*.txt,LICENSE -Destination app -Force
Copy-Item licenses/* app\licenses -Force
Copy-Item src/engine/* app\runtime -Recurse -Force
$net="$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319"
$ocrRefs=@('Foundation','Storage','Graphics','Media','Globalization')|ForEach-Object {"/r:$env:WINDIR\System32\WinMetadata\Windows.$_.winmd"}
& "$net\csc.exe" /nologo /codepage:65001 /platform:x64 /optimize /target:exe /out:app\runtime/QuillText.exe /r:System.Runtime.WindowsRuntime.dll "/r:$env:WINDIR\Microsoft.NET\assembly\GAC_MSIL\System.Runtime\v4.0_4.0.0.0__b03f5f7f11d50a3a\System.Runtime.dll" $ocrRefs src\windows\QuillText.cs
if($LASTEXITCODE){throw 'compile Windows OCR'}
$net="$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319"
$refs=@('PresentationFramework','WindowsBase','PresentationCore') | ForEach-Object {"/r:$net\WPF\$_.dll"}
$refs+=@('/r:System.Xaml.dll','/r:System.Web.Extensions.dll','/r:System.Windows.Forms.dll','/r:System.Drawing.dll')
& "$net\csc.exe" /nologo /codepage:65001 /platform:x64 /optimize /target:winexe /win32icon:app\ChemScanQuill.ico /out:app\ChemScanQuill.exe $refs src\windows\Main.cs src\windows\DrawSearch.cs src\windows\Project.cs
if($LASTEXITCODE){throw 'compile'}

} finally {Pop-Location}
