$ErrorActionPreference='Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
$net="$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319"
$refs=@('PresentationFramework','WindowsBase','PresentationCore') | ForEach-Object {"/r:$net\WPF\$_.dll"}
& "$net\csc.exe" /nologo /codepage:65001 /platform:x64 /out:app\UpdateTests.exe $refs /r:System.Xaml.dll /r:System.Web.Extensions.dll src\windows\Project.cs tests\UpdateTests.cs
if($LASTEXITCODE){throw "Test compile failed"}
.\app\UpdateTests.exe
if($LASTEXITCODE){throw "Test failed"}
} finally {Pop-Location}
