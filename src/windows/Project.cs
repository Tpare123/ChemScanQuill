using System;
using System.IO;
using System.Net;
using System.Linq;
using System.Threading.Tasks;
using System.Text.RegularExpressions;
using System.Web.Script.Serialization;
using System.Collections.Generic;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Markup;
using System.Diagnostics;

[assembly:System.Reflection.AssemblyVersion("0.17.0.0")]
[assembly:System.Reflection.AssemblyFileVersion("0.17.0.0")]

internal static class Project {
 internal const string Repo="https://github.com/Tpare123/ChemScanQuill";
 internal const string Api="https://api.github.com/repos/Tpare123/ChemScanQuill/releases/latest";
 internal static readonly Version Current=new Version(typeof(Project).Assembly.GetName().Version.ToString(3));
 internal sealed class Result {
  internal Version Version;
  internal string Link,Hash;
 }
 static readonly object gate=new object();
 static Task<Result> pending;
 static DateTime retry;
 static Result cached;
 static string etag;
 internal static Result Parse(string json) {
  var obj=new JavaScriptSerializer().Deserialize<Dictionary<string,object>>(json);
  if((bool)obj["draft"]||(bool)obj["prerelease"])throw new InvalidDataException();
  string tag=(string)obj["tag_name"];
  if(!Regex.IsMatch(tag,@"\Av(0|[1-9]\d{0,7})\.(0|[1-9]\d{0,7})\.(0|[1-9]\d{0,7})\z"))throw new InvalidDataException();
  var version=new Version(tag.Substring(1));
  string link=Repo+"/releases/tag/"+tag;
  if((string)obj["html_url"]!=link)throw new InvalidDataException();
  string name="ChemScanQuill-"+version+"-win-x64.zip";
  var asset=((System.Collections.IEnumerable)obj["assets"]).Cast<Dictionary<string,object>>().Single(a=>(string)a["name"]==name);
  if((string)asset["state"]!="uploaded"||Convert.ToInt64(asset["size"])<=0||
    (string)asset["browser_download_url"]!=Repo+"/releases/download/"+tag+"/"+name)throw new InvalidDataException();
  var digest=(string)asset["digest"];
  if(digest==null||!Regex.IsMatch(digest,@"\Asha256:[a-fA-F0-9]{64}\z"))throw new InvalidDataException();
  return new Result{Version=version,Link=link,Hash=digest.Substring(7)};
 }
 internal static string Status(Version current,Version remote){
  return remote>current?"发现新版本  v"+remote:remote==current?"当前已是最新正式版":"当前版本高于最新正式版";
 }
 internal static DateTime Backoff(DateTime now,string after,string reset){
  long n; DateTime utc;
  if(long.TryParse(after,out n)&&n>0)return now.AddSeconds(Math.Min(n,86400));
  if(DateTime.TryParse(after,out utc)&&utc.ToUniversalTime()>now)return utc.ToUniversalTime();
  if(long.TryParse(reset,out n)&&n>0&&n<253402300799L){
   utc=new DateTime(1970,1,1,0,0,0,DateTimeKind.Utc).AddSeconds(n);
   if(utc>now)return utc;
  }
  return now.AddMinutes(2);
 }
 internal static Task<Result> Check(){
  lock(gate){
   if(pending==null||pending.IsCompleted)pending=Task.Run(()=>Fetch());
   return pending;
  }
 }
 internal static Result FromChecksum(string tag,string line){
  var match=Regex.Match(line.Trim(),@"\A([0-9a-fA-F]{64}) +\*?ChemScanQuill-([0-9]{1,8}\.[0-9]{1,8}\.[0-9]{1,8})-win-x64\.zip\z");
  if(!match.Success||tag!="v"+match.Groups[2].Value)throw new InvalidDataException();
  return new Result{Version=new Version(tag.Substring(1)),Hash=match.Groups[1].Value,Link=Repo+"/releases/tag/"+tag};
 }
 static Result StableFile(){
  // Follow the latest stable release only, with an explicit host and path allowlist.
  Uri uri=new Uri(Repo+"/releases/latest/download/SHA256SUMS.txt");
  string tag=null;
  for(int hop=0;hop<4;hop++){
   var req=(HttpWebRequest)WebRequest.Create(uri);
   req.UserAgent="ChemScanQuill/"+Current;req.AllowAutoRedirect=false;
   req.Timeout=7000;req.ReadWriteTimeout=7000;
   using(var response=(HttpWebResponse)req.GetResponse()){
    if(response.StatusCode==HttpStatusCode.OK){
     if(tag==null)throw new InvalidDataException();
     using(var r=new StreamReader(response.GetResponseStream())){
      char[] text=new char[1024];int len=r.ReadBlock(text,0,text.Length);
      if(len==text.Length)throw new InvalidDataException();
      return FromChecksum(tag,new string(text,0,len));
     }
    }
    if((int)response.StatusCode<301||(int)response.StatusCode>308)throw new InvalidDataException();
    uri=new Uri(uri,response.Headers["Location"]);
    if(uri.Scheme!="https"||!uri.IsDefaultPort||uri.UserInfo!="")throw new InvalidDataException();
    if(uri.Host=="github.com"){
     var match=Regex.Match(uri.AbsolutePath,@"^/Tpare123/ChemScanQuill/releases/download/(v[0-9]+\.[0-9]+\.[0-9]+)/SHA256SUMS\.txt$");
     if(!match.Success)throw new InvalidDataException();
     tag=match.Groups[1].Value;
    }else if(tag==null||uri.Host!="release-assets.githubusercontent.com")throw new InvalidDataException();
   }
  }
  throw new InvalidDataException();
 }
 static Result fallback;
 static Result Fetch(){
  if(DateTime.UtcNow<retry){
   if(fallback!=null)return fallback;
   throw new TimeoutException();
  }
  // Older .NET Framework launchers can default to TLS 1.0. Keep OS certificate checks.
  ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;
  var req=(HttpWebRequest)WebRequest.Create(Api);
  req.Method="GET";req.UserAgent="ChemScanQuill/"+Current;req.Accept="application/vnd.github+json";
  req.Timeout=12000;req.ReadWriteTimeout=12000;req.AllowAutoRedirect=false;
  if(cached!=null&&!String.IsNullOrEmpty(etag))req.Headers[HttpRequestHeader.IfNoneMatch]=etag;
  try{
   using(var res=(HttpWebResponse)req.GetResponse()){
    if(res.StatusCode==HttpStatusCode.NotModified&&cached!=null)return cached;
    if(res.StatusCode!=HttpStatusCode.OK||res.ContentLength>1048576)throw new InvalidDataException();
    using(var reader=new StreamReader(res.GetResponseStream())){
     var buf=new char[1048577];int n=reader.ReadBlock(buf,0,buf.Length);
     if(n>=buf.Length)throw new InvalidDataException();
     var v=Parse(new string(buf,0,n));
     etag=res.Headers["ETag"];return cached=v;
    }
   }
  }catch(WebException ex){
   using(var res=ex.Response as HttpWebResponse){
    if(res!=null){
     if((int)res.StatusCode==304&&cached!=null)return cached;
     if((int)res.StatusCode==429||(int)res.StatusCode==403){
      retry=Backoff(DateTime.UtcNow,res.Headers["Retry-After"],res.Headers["X-RateLimit-Reset"]);
      fallback=null;
      try{return fallback=StableFile();}catch{throw new TimeoutException();}
     }
     if((int)res.StatusCode==404)throw new FileNotFoundException();
    }
   }
   throw;
  }
 }
 internal static void Show(Window owner,string root){
  var w=(Window)XamlReader.Parse(File.ReadAllText(Path.Combine(root,"Project.xaml")));
  w.Owner=owner;w.Icon=owner.Icon;w.MaxHeight=SystemParameters.WorkArea.Height;w.MaxWidth=SystemParameters.WorkArea.Width;
  ((Image)w.FindName("logo")).Source=owner.Icon;
  ((TextBlock)w.FindName("version")).Text="v"+Current+"   /   Windows x64   /   正式版";
  var status=(TextBlock)w.FindName("status");
  var check=(Button)w.FindName("check");
  var get=(Button)w.FindName("getRelease");
  var hash=(TextBox)w.FindName("hash");
  string latest=Repo+"/releases";
  Action<string> open=url=>{try{Process.Start(new ProcessStartInfo(url){UseShellExecute=true});}catch{status.Text="无法打开浏览器，请复制地址  "+url;}};
  Action<string,string> bind=(id,url)=>{((Button)w.FindName(id)).Click+=(s,e)=>open(url);};
  bind("author","https://github.com/Tpare123");bind("site","https://tpare123.github.io/");
  bind("repo",Repo);bind("issues",Repo+"/issues");bind("license",Repo+"/blob/main/LICENSE");
  bind("history",Repo+"/releases");
  get.Click+=(s,e)=>open(latest);
  check.Click+=async(s,e)=>{
   check.IsEnabled=false;status.Text="正在查询 GitHub 正式版…";get.Visibility=hash.Visibility=Visibility.Collapsed;
   try{
    var release=await Check();
    latest=release.Link;
    status.Text=Status(Current,release.Version);
    hash.Text="SHA-256  "+release.Hash;
    hash.Visibility=get.Visibility=Visibility.Visible;
    get.Content=release.Version>Current?"前往下载":"查看发布页";
   }catch(TimeoutException){status.Text="GitHub 限流，请在 "+retry.ToLocalTime().ToString("HH:mm:ss")+" 后重试。";}
   catch(FileNotFoundException){status.Text="还未找到公开正式版，请查看发布记录。";}
   catch(WebException){status.Text="连接 GitHub 失败，请检查网络或代理后重试。";}
   catch(Exception){status.Text="版本或 Windows 安装包信息无效，请手动查看发布记录。";}
   finally{check.IsEnabled=true;}
  };
  w.ShowDialog();
 }
}
