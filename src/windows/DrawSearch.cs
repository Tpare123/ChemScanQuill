using System;
using System.IO;
using System.Diagnostics;
using Microsoft.Win32;
using System.Linq;
using System.Collections.Generic;
using System.Text.RegularExpressions;

internal sealed class DrawInstall {
 public string PathName,Source;
 public Version Version;
 public override string ToString(){return "ChemDraw "+Version+"  ·  "+Source+"    "+PathName;}
}
internal sealed class DrawSearch {
 readonly Dictionary<string,DrawInstall> items=new Dictionary<string,DrawInstall>(StringComparer.OrdinalIgnoreCase);
 static string Read(RegistryKey root,string key,string property=""){
  try{using(var k=root.OpenSubKey(key))return k==null?"":(k.GetValue(property) as string??"").Trim();}catch{return "";}
 }
 static IEnumerable<string> Subkeys(RegistryKey root,string key){
  try{using(var k=root.OpenSubKey(key))return k==null?new string[0]:k.GetSubKeyNames();}catch{return new string[0];}
 }
 internal static string Parse(string value){
  if(String.IsNullOrWhiteSpace(value))return null;
  var s=Environment.ExpandEnvironmentVariables(value.Trim());
  var match=Regex.Match(s,"^\"?([A-Za-z]:\\\\[^\"\\r\\n]*?\\\\ChemDraw\\.exe)\"?(?=\\s|,|$)",RegexOptions.IgnoreCase);
  return match.Success?match.Groups[1].Value:null;
 }
 internal static DrawInstall Check(string path,string source){
  try{
   if(String.IsNullOrEmpty(path)||!Regex.IsMatch(path,@"^[a-zA-Z]:\\")||!String.Equals(Path.GetFileName(path),"ChemDraw.exe",StringComparison.OrdinalIgnoreCase))return null;
   path=Path.GetFullPath(path);
   if(!File.Exists(path))return null;
   var v=FileVersionInfo.GetVersionInfo(path);
   if(!Regex.IsMatch((v.ProductName??"")+" "+v.FileDescription,@"\bChemDraw\b",RegexOptions.IgnoreCase)||v.FileMajorPart<1)return null;
   return new DrawInstall{PathName=path,Source=source,Version=new Version(v.FileMajorPart,v.FileMinorPart,v.FileBuildPart,v.FilePrivatePart)};
  }catch{return null;}
 }
 internal void Add(string raw,string source){
  var path=Parse(raw);
  if(path==null||items.ContainsKey(path))return;
  var hit=Check(path,source);
  if(hit!=null)items[hit.PathName]=hit;
 }
 internal void FromDirectory(string dir,string source){
  if(String.IsNullOrWhiteSpace(dir))return;
  dir=dir.Trim().Trim('"').TrimEnd('\\');
  Add(dir+@"\ChemDraw.exe",source);Add(dir+@"\ChemDraw\ChemDraw.exe",source);
 }
 void RegistryScan(RegistryView view){
  using(var classes=RegistryKey.OpenBaseKey(RegistryHive.ClassesRoot,view))
  using(var user=RegistryKey.OpenBaseKey(RegistryHive.CurrentUser,view))
  using(var machine=RegistryKey.OpenBaseKey(RegistryHive.LocalMachine,view)){
   foreach(string ext in new[]{".cdxml",".cdx"}){
    var current=Read(user,@"Software\Microsoft\Windows\CurrentVersion\Explorer\FileExts\"+ext+@"\UserChoice","ProgId");
    foreach(var type in new[]{current,Read(classes,ext),ext,"Applications\\ChemDraw.exe"})
     if(type!="")Add(Read(classes,type+@"\shell\open\command"),"文件关联");
   }
   foreach(var hive in new[]{user,machine}){
    const string prefix=@"Software\Microsoft\Windows\CurrentVersion\";
    Add(Read(hive,prefix+@"App Paths\ChemDraw.exe"),"应用路径");
    foreach(var key in Subkeys(hive,prefix+"Uninstall")){
     var uninstall=prefix+@"Uninstall\"+key;
     if(!Regex.IsMatch(Read(hive,uninstall,"DisplayName"),"ChemDraw|ChemOffice",RegexOptions.IgnoreCase))continue;
     FromDirectory(Read(hive,uninstall,"InstallLocation"),"安装记录");
     Add(Read(hive,uninstall,"DisplayIcon"),"安装记录");
    }
   }
   foreach(var name in new[]{"ChemDraw.Application",Read(classes,@"ChemDraw.Application\CurVer"),"ChemDraw.Document.6.0"}){
    var id=Read(classes,name+@"\CLSID");
    if(id!="")Add(Read(classes,@"CLSID\"+id+@"\LocalServer32"),"COM 注册");
   }
  }
 }
 internal List<DrawInstall> Results(){
  return items.Values.OrderBy(i=>i.Source=="手动指定"?0:i.Source=="文件关联"?1:i.Source=="运行中"?2:3).ThenByDescending(i=>i.Version).ThenBy(i=>i.PathName).ToList();
 }
 internal static List<DrawInstall> Scan(string manual){
  var s=new DrawSearch();
  s.Add(manual,"手动指定");
  foreach(var view in new[]{RegistryView.Registry64,RegistryView.Registry32})try{s.RegistryScan(view);}catch{}
  try{foreach(var p in Process.GetProcessesByName("ChemDraw"))using(p)try{s.Add(p.MainModule.FileName,"运行中");}catch{}}catch{}
  foreach(var dir in new[]{Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86),Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Programs")}){
   try{
    foreach(var company in Directory.EnumerateDirectories(dir).Where(d=>Regex.IsMatch(Path.GetFileName(d),"PerkinElmer|Revvity|CambridgeSoft|ChemDraw|ChemOffice",RegexOptions.IgnoreCase))){
     s.FromDirectory(company,"常用目录");
     try{foreach(var folder in Directory.EnumerateDirectories(company).Take(80))s.FromDirectory(folder,"常用目录");}catch{}
    }
   }catch{}
  }
  return s.Results();
 }
}
