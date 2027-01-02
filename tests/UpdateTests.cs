using System;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Threading.Tasks;
using System.Reflection;

class Test {
 static void Require(bool b){if(!b)throw new Exception("assertion failed");}
 static void Invalid(string s){
  try{Project.Parse(s);}catch{return;}
  throw new Exception("Invalid release accepted");
 }
 [STAThread] public static int Main(string[] args){
  try{
   string json="{\"draft\":false,\"prerelease\":false,\"tag_name\":\"v0.17.1\",\"html_url\":\""+Project.Repo+"/releases/tag/v0.17.1\",\"assets\":[{\"name\":\"ChemScanQuill-0.17.1-win-x64.zip\",\"state\":\"uploaded\",\"size\":900,\"digest\":\"sha256:"+new string('a',64)+"\",\"browser_download_url\":\""+Project.Repo+"/releases/download/v0.17.1/ChemScanQuill-0.17.1-win-x64.zip\"}]}";
   var result=Project.Parse(json);
   Require(result.Version==new Version(0,17,1));
   Require(Project.Status(result.Version,result.Version).Contains("最新"));
   Require(Project.Status(new Version(0,16,0),result.Version).Contains("发现"));
   Invalid(json.Replace("false","true"));Invalid(json.Replace("github.com","example.org"));
   Invalid(json.Replace("v0.17.1","v0.17.1-beta"));Invalid(json.Replace("sha256:","sha1:"));
   Invalid(json.Replace("x64","arm64"));Invalid("{}");
   Require(Project.FromChecksum("v0.17.1",new string('a',64)+"  ChemScanQuill-0.17.1-win-x64.zip").Version==result.Version);
   try{Project.FromChecksum("v0.17.2",new string('a',64)+"  ChemScanQuill-0.17.1-win-x64.zip");throw new Exception("stale checksum");}catch(InvalidDataException){}
   var now=DateTime.UtcNow;Require(Project.Backoff(now,"120",null)==now.AddSeconds(120));
   if(args.Length>0 && args[0]=="live"){
    var v=Project.Check().GetAwaiter().GetResult();
    Console.WriteLine(Project.Status(Project.Current,v.Version)+" "+v.Hash);
    Require(v.Version==Project.Current);
    Console.WriteLine(Project.Check().GetAwaiter().GetResult().Version);
    return 0;
   }
   var app=new Application();
   foreach(string n in new[]{"Main","Assist","Guide","Storage","Project"}){
    var w=(Window)XamlReader.Parse(File.ReadAllText("app/"+n+".xaml"));
    if(n=="Main")Require(w.FindName("github")!=null);
    if(n!="Main"&&n!="Project")continue;
    if(n=="Project"){
     ((TextBlock)w.FindName("version")).Text="v"+Project.Current+"   /   Windows x64   /   正式版";
     ((Image)w.FindName("logo")).Source=new IconBitmapDecoder(new Uri(Path.GetFullPath("app/ChemScanQuill.ico")),BitmapCreateOptions.PreservePixelFormat,BitmapCacheOption.OnLoad).Frames[0];
    }
    var panel=(Panel)(n=="Project"?((ScrollViewer)w.Content).Content:w.Content);
    panel.Background=w.Background;
    panel.Resources.MergedDictionaries.Add(w.Resources);
    panel.SetValue(System.Windows.Documents.TextElement.FontFamilyProperty,w.FontFamily);
    panel.SetValue(System.Windows.Documents.TextElement.FontSizeProperty,w.FontSize);
    panel.SetValue(System.Windows.Documents.TextElement.ForegroundProperty,w.Foreground);
    int width=n=="Project"?550:740,height=n=="Project"?450:620;
    panel.Measure(new Size(width,height));panel.Arrange(new Rect(0,0,width,height));panel.UpdateLayout();
    Require(((Button)w.FindName(n=="Project"?"check":"github")).ActualWidth>=30);
    if(n=="Project"){
     var bmp=new RenderTargetBitmap(width,height,96,96,PixelFormats.Pbgra32);
     bmp.Render(panel);var enc=new PngBitmapEncoder();enc.Frames.Add(BitmapFrame.Create(bmp));
     using(var output=File.Create("project-preview.png"))enc.Save(output);
    }
   }
   Console.WriteLine("PASS offline release policy and XAML");
   return 0;
  }catch(Exception e){Console.WriteLine(e);return 1;}
 }
}
