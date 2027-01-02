using System;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Input;
using System.Windows.Markup;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using Microsoft.Win32;
using F=System.Windows.Forms;
using D=System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;

public class Capture:F.Form {
 Point start; D.Rectangle area; bool down; public BitmapSource Result;
 public Capture(D.Bitmap frame,D.Rectangle bounds){
  FormBorderStyle=F.FormBorderStyle.None; StartPosition=F.FormStartPosition.Manual;
  Bounds=bounds; TopMost=true;DoubleBuffered=true;BackgroundImage=frame;Cursor=F.Cursors.Cross;
  KeyDown+=(s,e)=>{if(e.KeyCode==F.Keys.Escape)Close();};
  MouseDown+=(s,e)=>{if(e.Button!=F.MouseButtons.Left){Close();return;}start=new Point(e.X,e.Y);down=true;};
  MouseMove+=(s,e)=>{if(!down)return;area=D.Rectangle.Intersect(ClientRectangle,new D.Rectangle(Math.Min((int)start.X,e.X),Math.Min((int)start.Y,e.Y),Math.Abs(e.X-(int)start.X),Math.Abs(e.Y-(int)start.Y)));Invalidate();};
  MouseUp+=(s,e)=>{if(!down)return;down=false;if(area.Width<6||area.Height<6)return;
   using(var part=frame.Clone(area,D.Imaging.PixelFormat.Format24bppRgb))using(var mem=new MemoryStream()){
    part.Save(mem,ImageFormat.Png);mem.Position=0;Result=MainApp.Load(mem);
   }Close();};
 }
 protected override void OnPaint(F.PaintEventArgs e){
  base.OnPaint(e);using(var brush=new D.SolidBrush(D.Color.FromArgb(85,0,18,30)))e.Graphics.FillRectangle(brush,ClientRectangle);
  if(area.Width>0&&area.Height>0){e.Graphics.DrawImage(BackgroundImage,area,area,D.GraphicsUnit.Pixel);e.Graphics.DrawRectangle(D.Pens.Turquoise,area);}
 }
}
public class MainApp{
 [DllImport("user32.dll")]static extern bool SetProcessDpiAwarenessContext(IntPtr value);
 static string root=AppDomain.CurrentDomain.BaseDirectory;
 [DllImport("shell32.dll",CharSet=CharSet.Unicode,ExactSpelling=true)]
 static extern int SetCurrentProcessExplicitAppUserModelID(string id);
 static string legacy=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"ChemScan","config.txt");
 string home,prefs,dest,scratch,exe="",last="";
 string DefaultOutput {get{return Path.Combine(home,"识别结果");}}
 string DefaultTemp {get{return Path.Combine(home,"临时处理");}}
 static string Normal(string p){
  if(String.IsNullOrWhiteSpace(p)||!Path.IsPathRooted(p)||(!p.StartsWith(@"\\")&&(p.Length<3||p[1]!=':'||p[2]!='\\')))throw new IOException("请选择完整的文件夹路径");
  string value=Path.GetFullPath(p);
  return value.Length==Path.GetPathRoot(value).Length?value:value.TrimEnd('\\');
 }
 static bool Under(string p,string parent){
  return (Normal(p).TrimEnd('\\')+"\\").StartsWith(Normal(parent).TrimEnd('\\')+"\\",StringComparison.OrdinalIgnoreCase);
 }
 static void Writable(string folder,long minimum){
  string drive=Path.GetPathRoot(folder);
  if(!drive.StartsWith(@"\\")&&new DriveInfo(drive).AvailableFreeSpace<minimum)throw new IOException("磁盘可用空间不足，请更换位置");
  Directory.CreateDirectory(folder);
  using(var probe=new FileStream(Path.Combine(folder,Guid.NewGuid().ToString("N")+".tmp"),FileMode.CreateNew,FileAccess.Write,FileShare.None,1,FileOptions.DeleteOnClose)){probe.WriteByte(0);}
 }
 string ChooseHome(){
  var sid=System.Security.Principal.WindowsIdentity.GetCurrent().User.Value;
  var here=Normal(root);
  var system=Path.GetPathRoot(Environment.SystemDirectory);
  var near=Path.Combine(here,"用户数据",sid);
  var choices=new List<string>();
  if(!Under(here,system))choices.Add(near);
  foreach(var drive in DriveInfo.GetDrives().OrderBy(x=>x.Name)){
   try{if(drive.DriveType==DriveType.Fixed&&drive.IsReady&&!Under(drive.Name,system))
    choices.Add(Path.Combine(drive.Name,"ChemScanQuill数据",sid));}catch(IOException){}
  }
  if(Under(here,system))choices.Add(near);
  choices.Add(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"ChemScanQuill","用户数据"));
  string existing=choices.FirstOrDefault(x=>File.Exists(Path.Combine(x,"配置","config.txt")));
  if(existing!=null)return existing;
  foreach(string candidate in choices){
   try{Writable(Path.Combine(candidate,"配置"),1048576);return candidate;}
   catch(IOException){}catch(UnauthorizedAccessException){}
  }
  throw new IOException("未找到可写的数据目录，请将程序完整解压到可写的非系统盘。");
 }
 void Paths(){
  var label=Get<TextBlock>("path");
  label.Text="输出到  "+dest;label.ToolTip=dest;
 }
 void LoadStorage(){
  home=ChooseHome();prefs=Path.Combine(home,"配置");
  dest=DefaultOutput;scratch=DefaultTemp;
  string file=Path.Combine(prefs,"config.txt");
  bool first=!File.Exists(file);
  string from=first?legacy:file;
  if(File.Exists(from)){
   var a=File.ReadAllLines(from);
   if(a.Length<2||a.Length>3)throw new IOException("配置格式异常，请保留并检查 "+from);
   if(a[0]!="")dest=Normal(a[0]);
   exe=a[1];
   if(a.Length==3&&a[2]!="")scratch=Normal(a[2]);
  }
  if(first)Persist(dest,scratch);
  if(dest==DefaultOutput)Directory.CreateDirectory(dest);
  if(scratch==DefaultTemp)Directory.CreateDirectory(scratch);
  Paths();
 }
 void Persist(string output,string work){
  Directory.CreateDirectory(prefs);
  string file=Path.Combine(prefs,"config.txt"),tmp=Path.Combine(prefs,Guid.NewGuid().ToString("N")+".tmp");
  try{
   File.WriteAllLines(tmp,new[]{output==DefaultOutput?"":output,exe,work==DefaultTemp?"":work});
   if(File.Exists(file))File.Replace(tmp,file,null);else File.Move(tmp,file);
  }finally{if(File.Exists(tmp))File.Delete(tmp);}
 }
 void Save(){Persist(dest,scratch);Paths();}
 void CheckFolders(string output,string work){
  if(Under(output,work)||Under(work,output))throw new IOException("结果和临时目录不能相同或相互包含。");
  foreach(var folder in new[]{output,work}){
   foreach(string reserved in new[]{Path.Combine(root,"runtime"),Path.Combine(root,".codex-backups"),prefs})
    if(Under(folder,reserved)||Under(reserved,folder))throw new IOException("请另选独立文件夹，避开程序、配置与备份。");
   if(folder.Length>155)throw new IOException("路径太长，请选用较短的目录。");
   if(folder!=DefaultOutput&&folder!=DefaultTemp&&!Directory.Exists(folder))
    throw new IOException("目录不可用，请连接磁盘或在存储设置中重新选择。\n"+folder);
   Writable(folder,32L*1024*1024);
  }
 }
 void ApplyStorage(string output,string work){
  output=Normal(output);work=Normal(work);
  CheckFolders(output,work);
  Persist(output,work);
  if(dest!=output)last="";
  dest=output;scratch=work;Paths();
 }
 void StorageDialog(){
  var dlg=(Window)XamlReader.Parse(File.ReadAllText(Path.Combine(root,"Storage.xaml")));
  dlg.Owner=w;dlg.Icon=w.Icon;
  dlg.MaxHeight=SystemParameters.WorkArea.Height;dlg.MaxWidth=SystemParameters.WorkArea.Width;
  var warning=(TextBlock)dlg.FindName("warning");
  var output=(TextBox)dlg.FindName("output");var work=(TextBox)dlg.FindName("work");
  output.Text=dest;work.Text=scratch;
  ((TextBox)dlg.FindName("prefs")).Text=prefs;
  Action<string,TextBox,string> wire=(key,box,def)=>{
   ((Button)dlg.FindName(key+"Choose")).Click+=(s,e)=>{
    using(var f=new F.FolderBrowserDialog()){
     f.SelectedPath=box.Text;f.Description="请选择独立文件夹，已有文件保持原位";
     if(f.ShowDialog()==F.DialogResult.OK){box.Text=f.SelectedPath;warning.Text="";}
    }
   };
   ((Button)dlg.FindName(key+"Reset")).Click+=(s,e)=>{box.Text=def;warning.Text="";};
  };
  wire("output",output,DefaultOutput);wire("work",work,DefaultTemp);
  ((Button)dlg.FindName("save")).Click+=(s,e)=>{
   try{ApplyStorage(output.Text,work.Text);dlg.DialogResult=true;}
   catch(Exception error){warning.Text="未保存。"+error.Message;}
  };
  dlg.ShowDialog();
 }
 static void WorkerPaths(ProcessStartInfo pi,string temp){
  foreach(string key in new[]{"TEMP","TMP","TMPDIR","TORCH_HOME","HF_HOME","MPLCONFIGDIR","XDG_CACHE_HOME","NUMBA_CACHE_DIR","YOLO_CONFIG_DIR"})
    pi.EnvironmentVariables[key]=temp;
  pi.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"]="1";
 }

 Window w; bool busy;Process proc;
 class Entry{public string report="";public BitmapSource image,result;public string name,note="";}
 List<Entry> list=new List<Entry>();
 T Get<T>(string n) where T:class{return w.FindName(n) as T;}
 bool On(string n){return Get<CheckBox>(n).IsChecked==true;}
 void Info(string s){Get<TextBlock>("status").Text=s;}
 void Bind(string n,Action a){Get<Button>(n).Click+=(s,e)=>a();}
 [STAThread]public static void Main(){
  SetCurrentProcessExplicitAppUserModelID("local.chemscanquill.desktop");
  try{SetProcessDpiAwarenessContext(new IntPtr(-4));}catch{}
  try{var app=new Application();app.DispatcherUnhandledException+=(s,e)=>{MessageBox.Show(e.Exception.Message,"ChemScanQuill");e.Handled=true;};
   var main=new MainApp();main.Init();app.Run(main.w);
  }catch(Exception e){MessageBox.Show(e.Message,"ChemScanQuill");}
 }
 public static BitmapSource Load(Stream stream){
  var bm=BitmapFrame.Create(stream,BitmapCreateOptions.PreservePixelFormat,BitmapCacheOption.OnLoad);
  if((long)bm.PixelWidth*bm.PixelHeight>32000000)throw new Exception("图片超过 3200 万像素，请裁剪");
  bm.Freeze();return bm;
 }
 Window guide;
 static readonly string[][] topics={
  new[]{"从图片到可编辑的结构","本机离线识别，生成 ChemDraw 校对底稿。建议先试一张清晰的单分子图。",
   "添加图片","多选本地图片、拖入文件，或按 Ctrl+V 逐张粘贴。点击图片可以放大查看。",
   "选择识别方式","单个分子保留默认设置。要保留箭头、试剂和文字，请勾选“反应图与文字”。",
   "确认并校对","点击“确定并识别”。完成后点击缩略图预览，或从“查看结果”打开 CDXML。",
   "建议先核对原子连接和手性，再检查电荷、上下标与反应条件。"},
  new[]{"截图与拾影","框选时保留结构边缘和所有上标，尽量避开正文、图注与页码。",
   "单次截图  ·  F2","主窗口会暂时隐藏。按住鼠标左键拖出选区，松开后图片加入列表。按 Esc 或右键取消。",
   "连续截图","连续框选可添加多张图片。按 Esc 或右键结束，已截取的图片会保留。滚动文献前请先结束连续截图。",
   "让拾影自动粘贴","回到 ChemScanQuill 主窗口，按拾影的绑定快捷键（默认 Ctrl+Alt+B），再用拾影截图。绑定会更改拾影当前的粘贴目标。",
   "没有收到截图时，可在主窗口按 Ctrl+V。快捷键以本机拾影设置为准。"},
  new[]{"选择识别模式","识别方式对当前列表中的所有图片生效。单分子图与完整反应图建议分批处理。",
   "单个结构","尽量一张图片只放一个分子。“自动美化”会重新排版，识别后请检查楔线、虚线和双键构型。",
   "一图多结构","适用于相互分离的分子。需要把多张结果集中到同一份文件时，可勾选“合并文件”。",
   "反应图与文字","适合反应式、机理图与文字混排的图片。此模式按原图位置组织对象，每张图单独导出，暂时停用合并、美化和多结构选项。",
   "复杂配位或密集重叠区域可能仅保留轮廓。可补截局部放大图，逐个校对。"},
  new[]{"校对反应图","点击已完成的图片，对照原图与分区预览。边框标出检测范围，颜色无法反映化学正确率。",
   "橙色轮廓  ·  优先复核","此处只保留图形线条。请在 ChemDraw 中补画原子和键，尤其注意桥联配位、环系交叉和取代基。",
   "青绿结构与紫色标记","核对结构、箭头方向、反应物与产物的归属。候选结构、电子点与配位方向都可能有误，重存后请再核对步骤。",
   "蓝色文字  ·  逐行比对","重点看数字比例、温度、收率和上下标。区分小写 l 与大写 I、氧原子 O 与数字 0。",
   "同名 review.png 可随时回看分区。正式使用前，请逐项对照原始文献。"},
  new[]{"导出与 ChemDraw","点击“存储位置”可分别更改结果和临时目录，也能恢复默认。每批结果单独保存，旧文件保留原位。",
   "选择 ChemDraw","启动时自动查找本机安装版本。也可从下拉列表固定版本。安装或移动后点“重新检测”，仍找不到时手动指定 ChemDraw.exe。",
   "打开结果","勾选“自动打开 ChemDraw”后，识别完成会调用选中的版本。没有安装 ChemDraw 也可以先保存文件。",
   "查看配套文件","CDXML 是编辑底稿。反应图模式还会生成 TXT 文字、JSON 对象清单和带有分区框的 PNG 校对图。",
   "请保留原始图片。校对图包含原图内容，分享结果时请留意文件范围。"},
  new[]{"AI 辅助识别","默认只使用本地模型。每次启动都需要重新选择是否启用 AI。",
   "连接一个视觉模型","点击右上角“AI 设置”。使用 Codex 时请先确认 CLI 的登录方式。DeepSeek Harness 和 Antigravity 需要配置支持读图的命令行程序。",
   "确认图片允许外发","每张图最多两轮校对，每轮可能多次计费。先发送原图和本地初稿，让 AI 提出修正，通过本地检查后再导出。服务可能保存记录并计费。",
   "看懂匹配度","导出后，AI 对照原图和实际成品评估匹配度与置信等级。点击卡片查看差异位置、原图与成品内容，以及初稿修改记录。终审失败时显示“未评估”。",
   "匹配度是 AI 估计值。请人工核对手性、箭头、电子和反应步骤。"}
 };
 Window MakeGuide(){
  Window g;
  using(var stream=File.OpenRead(Path.Combine(root,"Guide.xaml")))g=(Window)XamlReader.Load(stream);
  var area=SystemParameters.WorkArea;
  g.MinWidth=Math.Min(g.MinWidth,area.Width);g.MinHeight=Math.Min(g.MinHeight,area.Height);
  g.MaxWidth=area.Width;g.MaxHeight=area.Height;g.Icon=w.Icon;
  var nav=(ListBox)g.FindName("sections");
  var reader=(ScrollViewer)g.FindName("reader");
  var steps=(StackPanel)g.FindName("steps");
  Action refresh=()=>{
   int i=nav.SelectedIndex;if(i<0||i>=topics.Length)return;
   string[] page=topics[i];
   ((TextBlock)g.FindName("heading")).Text=page[0];
   ((TextBlock)g.FindName("intro")).Text=page[1];
   ((TextBlock)g.FindName("hint")).Text=page[8];
   ((TextBlock)g.FindName("pageNumber")).Text=(i+1)+"  /  "+topics.Length;
   steps.Children.Clear();
   for(int j=2;j<8;j+=2){
    var row=new DockPanel();
    var count=new TextBlock{Text="0"+(j/2),FontSize=14,FontFamily=new FontFamily("Segoe UI"),FontWeight=FontWeights.SemiBold,Foreground=new SolidColorBrush(Color.FromRgb(0,122,111)),Width=30,Margin=new Thickness(0,1,0,0)};
    DockPanel.SetDock(count,Dock.Left);row.Children.Add(count);
    var body=new StackPanel();
    body.Children.Add(new TextBlock{Text=page[j],FontSize=15,FontWeight=FontWeights.SemiBold,TextWrapping=TextWrapping.Wrap});
    body.Children.Add(new TextBlock{Text=page[j+1],LineHeight=22,TextWrapping=TextWrapping.Wrap,Margin=new Thickness(0,4,0,15),Foreground=new SolidColorBrush(Color.FromRgb(63,88,102))});
    row.Children.Add(body);steps.Children.Add(row);
   }
   reader.ScrollToTop();
  };
  nav.SelectionChanged+=(s,e)=>refresh();refresh();
  ((Button)g.FindName("closeGuide")).Click+=(s,e)=>g.Close();
  g.PreviewKeyDown+=(s,e)=>{if(e.Key==Key.Escape){e.Handled=true;g.Close();}};
  return g;
 }
 void ShowGuide(){
  if(guide!=null){if(guide.WindowState==WindowState.Minimized)guide.WindowState=WindowState.Normal;guide.Activate();return;}
  try{
   guide=MakeGuide();guide.Owner=w;
   guide.Closed+=(s,e)=>{guide=null;if(w.IsVisible)Get<Button>("help").Focus();};
   guide.Show();
  }catch(Exception ex){guide=null;Info("暂时无法加载使用说明，请检查 Guide.xaml。"+ex.Message);}
 }
 class Provider {
  public string kind,exe,url,model,key;
  public bool allowCharges;
  public int index;
  public string Title {get{return new[]{"Codex","DeepSeek Harness","Antigravity","DeepSeek API","OpenAI API","自定义 API"}[index];}}
 }
 Provider ai;
 static string FindOnPath(string file){
  foreach(string folder in (Environment.GetEnvironmentVariable("PATH")??"").Split(';')){
   try{
    string p=folder.Trim().Trim('"');
    if(!Path.IsPathRooted(p)||p.StartsWith(@"\\")||p.Length<3||p[1]!=':'||p[2]!='\\')continue;
    var candidate=Path.Combine(p,file);if(File.Exists(candidate))return candidate;
   }catch(ArgumentException){}
  }
  return "";
 }
 static string DetectAgent(int n,out bool running){
  running=false;string name=new[]{"codex","dsh","agy"}[n];
  foreach(var entry in Process.GetProcessesByName(name))using(entry){
   try{var path=entry.MainModule.FileName;
    if(name=="codex"&&path.IndexOf(@"\WindowsApps\",StringComparison.OrdinalIgnoreCase)>=0)continue;
    if(File.Exists(path)){running=true;return path;}
   }catch(Exception){}
  }
  string exe=FindOnPath(name+".exe");if(exe!="")return exe;
  var home=Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
  if(n==0){
   string dir=Path.Combine(home,@"AppData\Local\OpenAI\Codex\bin");
   try{
    if(Directory.Exists(dir))foreach(string sub in Directory.GetDirectories(dir).OrderByDescending(p=>Directory.GetLastWriteTimeUtc(p))){
     string bin=Path.Combine(sub,"codex.exe");if(File.Exists(bin))return bin;
    }
   }catch(Exception){}
  }
  if(n==1){
   foreach(var hive in new[]{Registry.CurrentUser,Registry.LocalMachine}){
    try{
     using(var rootKey=hive.OpenSubKey(@"Software\Microsoft\Windows\CurrentVersion\Uninstall")){
      if(rootKey==null)continue;
      foreach(var key in rootKey.GetSubKeyNames())using(var item=rootKey.OpenSubKey(key)){
       if(item==null||!String.Equals(item.GetValue("DisplayName") as string,"DeepSeek Harness",StringComparison.OrdinalIgnoreCase))continue;
       string dir=item.GetValue("InstallLocation") as string;
       if(String.IsNullOrEmpty(dir)||!Path.IsPathRooted(dir))continue;
       string host=Path.Combine(dir,"DeepSeek Harness.exe");
       if(File.Exists(host)&&File.Exists(Path.Combine(dir,@"resources\app.asar")))return host;
      }
     }
    }catch(System.Security.SecurityException){}catch(UnauthorizedAccessException){}catch(IOException){}
   }
  }
  if(n==2){
   string cli=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),@"agy\bin\agy.exe");
   if(File.Exists(cli))return cli;
  }
  var local=Path.Combine(home,".local","bin",name+".exe");
  return File.Exists(local)?local:"";
 }
 Window AssistDialog(){
  var g=(Window)XamlReader.Parse(File.ReadAllText(Path.Combine(root,"Assist.xaml")));
  g.Icon=w.Icon;
  var area=SystemParameters.WorkArea;
  g.MinWidth=Math.Min(g.MinWidth,area.Width);g.MinHeight=Math.Min(g.MinHeight,area.Height);
  g.MaxWidth=area.Width;g.MaxHeight=area.Height;
  var combo=(ComboBox)g.FindName("provider");
  var url=(TextBox)g.FindName("url");var model=(TextBox)g.FindName("model");var pass=(PasswordBox)g.FindName("key");
  var bin=(TextBox)g.FindName("binary");var state=(TextBlock)g.FindName("state");var hint=(TextBlock)g.FindName("hint");var error=(TextBlock)g.FindName("error");
  Action detect=()=>{
   if(combo.SelectedIndex<0||combo.SelectedIndex>2)return;
   bool running;bin.Text=DetectAgent(combo.SelectedIndex,out running);bin.ToolTip=bin.Text;
   state.Text=bin.Text==""?"未检测到 CLI，可手动选择":running?"检测到正在运行的 CLI":"已找到本机 CLI，登录状态待验证";
  };
  combo.SelectionChanged+=(s,e)=>{
   int n=combo.SelectedIndex;if(n<0)return;
   pass.Clear();error.Text="";
   ((StackPanel)g.FindName("cliPanel")).Visibility=n<3?Visibility.Visible:Visibility.Collapsed;
   ((StackPanel)g.FindName("apiPanel")).Visibility=n>=3?Visibility.Visible:Visibility.Collapsed;
   if(n<3){
    detect();
    if(ai!=null&&ai.index==n&&File.Exists(ai.exe)&&bin.Text!=ai.exe){
     bin.Text=ai.exe;bin.ToolTip=bin.Text;state.Text="沿用本次选择的程序";
    }
    hint.Text=new[]{
     "仅接受官方签名程序和可确认的 ChatGPT 登录。订阅用量耗尽后可能使用额外点数。",
     "支持官方签名的 DeepSeek Harness 桌面安装和 dsh.exe。headless 可能使用 API 密钥并扣充值余额，不能以桌面登录判断。",
     "需要已登录的 agy CLI 和可读图的模型。只打开编辑器可能无法使用。权限不足时会回退本地。"
    }[n]+"  请核对程序路径。智能体可能保留使用记录。";
   }else{
    url.IsReadOnly=n!=5;
    url.Text=n==3?"https://api.deepseek.com/chat/completions":n==4?"https://api.openai.com/v1/chat/completions":"";
    model.Text=n==3?"deepseek-flash":n==4?"gpt-4.1-mini":"";
    if(ai!=null&&ai.index==n){url.Text=ai.url;model.Text=ai.model;pass.Password=ai.key;}
    hint.Text=n==5?"填写受信任的完整 Chat Completions 地址，模型须支持图片。仅本机回环地址允许 HTTP。":"API 单独计费，会员订阅不抵扣 API 费用。密钥仅供本次程序运行使用。";
   }
  };
  url.TextChanged+=(s,e)=>pass.Clear();
  ((Button)g.FindName("detect")).Click+=(s,e)=>detect();
  ((Button)g.FindName("browse")).Click+=(s,e)=>{
   var dlg=new OpenFileDialog{Filter="命令行程序|*.exe"};
   if(dlg.ShowDialog(g)==true){bin.Text=dlg.FileName;bin.ToolTip=bin.Text;state.Text="已手动选择，请确认程序来源";}
  };
  ((Button)g.FindName("enable")).Click+=(s,e)=>{
   int n=combo.SelectedIndex;
   var cfg=new Provider{index=n,kind=new[]{"codex","dsh","agy","api","api","api"}[n]};
   if(n<3){
    cfg.exe=bin.Text;
    if(!File.Exists(cfg.exe)){error.Text="请先安装或选择 CLI";return;}
   }else{
    cfg.url=url.Text.Trim();cfg.key=pass.Password.Trim();cfg.model=model.Text.Trim();
    Uri end;
    if(!Uri.TryCreate(cfg.url,UriKind.Absolute,out end)||end.UserInfo!=""||end.Fragment!=""||end.Query!=""||
      (end.Scheme!="https"&&!(end.Scheme=="http"&&new[]{"127.0.0.1","localhost","[::1]"}.Contains(end.Host)))){
     error.Text="请检查接口地址";return;
    }
    if(cfg.model==""||cfg.model.Length>180){error.Text="请填写视觉模型";return;}
    if(cfg.key==""&&(n!=5||!end.IsLoopback)){error.Text="请填写 API 密钥";return;}
   }
   ai=cfg;pass.Clear();g.DialogResult=true;
  };
  combo.SelectedIndex=ai==null?0:ai.index;
  return g;
 }
 void ConfigureAI(){
  if(busy)return;
  try{var g=AssistDialog();g.Owner=w;g.ShowDialog();}
  catch(Exception ex){Info("无法加载 AI 设置。"+ex.Message);}
  Get<CheckBox>("assist").IsChecked=ai!=null;
  Get<Button>("configure").Content=ai==null?"AI 设置":ai.Title+"  ·  设置";
 }
 void ReviewAI(Entry x){
  var body=new TextBox{Text=x.report,IsReadOnly=true,TextWrapping=TextWrapping.Wrap,VerticalScrollBarVisibility=ScrollBarVisibility.Auto,Padding=new Thickness(18),BorderThickness=new Thickness(0),FontSize=14,FontFamily=w.FontFamily,Foreground=w.Foreground};
  var panel=new DockPanel();
  var head=new TextBlock{Text=x.name,Margin=new Thickness(18,13,18,13),FontWeight=FontWeights.SemiBold,TextTrimming=TextTrimming.CharacterEllipsis};
  DockPanel.SetDock(head,Dock.Top);panel.Children.Add(head);panel.Children.Add(body);
  var dlg=new Window{Owner=w,Icon=w.Icon,Title="AI 成品终审  ·  ChemScanQuill",Content=panel,Background=w.Background,Width=Math.Min(w.ActualWidth,620),Height=Math.Min(w.ActualHeight,515),WindowStartupLocation=WindowStartupLocation.CenterOwner};
  dlg.PreviewKeyDown+=(s,e)=>{if(e.Key==Key.Escape)dlg.Close();};dlg.ShowDialog();
 }
 // Contain child processes for cancellation. Never terminate an existing agent instance.
 [DllImport("kernel32.dll",CharSet=CharSet.Unicode)] static extern IntPtr CreateJobObject(IntPtr attrs,string name);
 [DllImport("kernel32.dll")]static extern bool AssignProcessToJobObject(IntPtr job,IntPtr process);
 [DllImport("kernel32.dll")]static extern bool TerminateJobObject(IntPtr job,uint code);
 [DllImport("kernel32.dll")]static extern bool CloseHandle(IntPtr h);
 IntPtr aiJob=IntPtr.Zero;
 void EndWorker(){
  if(aiJob!=IntPtr.Zero){TerminateJobObject(aiJob,1);CloseHandle(aiJob);aiJob=IntPtr.Zero;}
  try{if(proc!=null&&!proc.HasExited)proc.Kill();}catch{}
 }

 void Init(){
  w=(Window)XamlReader.Parse(File.ReadAllText(Path.Combine(root,"Main.xaml")));
  w.Icon=BitmapFrame.Create(new Uri(Path.Combine(root,"ChemScanQuill.ico")));Get<Image>("emblem").Source=new IconBitmapDecoder(new Uri(Path.Combine(root,"ChemScanQuill.ico")),BitmapCreateOptions.PreservePixelFormat,BitmapCacheOption.OnLoad).Frames.OrderByDescending(i=>i.PixelWidth).First();
  w.MaxHeight=SystemParameters.WorkArea.Height;w.MaxWidth=SystemParameters.WorkArea.Width;
  LoadStorage();

  Bind("folder",StorageDialog);
  Bind("locate",()=>{var f=new OpenFileDialog{Filter="ChemDraw|ChemDraw.exe"};if(f.ShowDialog()==true){if(DrawSearch.Check(f.FileName,"手动指定")==null){Info("请选择有效的 ChemDraw.exe");return;}exe=f.FileName;Save();ScanNow();}});
  Bind("rescan",ScanNow);
  var versions=Get<ComboBox>("versions");
  versions.SelectionChanged+=(s,e)=>{if(updating||versions.SelectedIndex<0)return;var hit=versions.SelectedItem as DrawInstall;exe=hit==null?"":hit.PathName;Save();ScanNow();};
  w.Loaded+=(s,e)=>ScanNow();
  Bind("add",()=>{var f=new OpenFileDialog{Multiselect=true,Filter="图片|*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff;*.gif"};if(f.ShowDialog()==true)Files(f.FileNames);});
  Bind("paste",Paste);Bind("snap",()=>Snap(false));Bind("repeat",()=>Snap(true));
  Action diagramMode=()=>{
    bool active=On("scheme");
    foreach(var name in new[]{"merge","multi","clean"})Get<CheckBox>(name).Visibility=active?Visibility.Collapsed:Visibility.Visible;
    Get<TextBlock>("schemeHelp").Visibility=active?Visibility.Visible:Visibility.Collapsed;
  };
  Get<CheckBox>("scheme").Checked+=(s,e)=>diagramMode();
  Get<CheckBox>("scheme").Unchecked+=(s,e)=>diagramMode();
  Bind("clear",()=>{list.Clear();Refresh();});Bind("go",Run);
  Bind("show",()=>{string dir=last==""?dest:last;if(dir==DefaultOutput)Directory.CreateDirectory(dir);
   if(Directory.Exists(dir))Process.Start(dir);else Info("结果目录不可用，请检查存储位置。");});
  Bind("help",ShowGuide);
  Bind("github",()=>Project.Show(w,root));
  Bind("configure",ConfigureAI);
  Get<CheckBox>("assist").Checked+=(s,e)=>{if(ai==null)ConfigureAI();};
  Get<CheckBox>("assist").Unchecked+=(s,e)=>{ai=null;Get<Button>("configure").Content="AI 设置";};
  w.PreviewKeyDown+=(s,e)=>{if(e.Key==Key.F1){e.Handled=true;ShowGuide();return;}if(busy)return;if(e.Key==Key.V&&Keyboard.Modifiers==ModifierKeys.Control){e.Handled=true;Paste();}if(e.Key==Key.F2){e.Handled=true;Snap(false);}};
  w.Drop+=(s,e)=>{if(!busy&&e.Data.GetDataPresent(DataFormats.FileDrop))Files((string[])e.Data.GetData(DataFormats.FileDrop));};
  w.Closing+=(s,e)=>{if(busy){e.Cancel=true;Info("请先取消识别");}};
  Refresh();
 }
 void Files(string[] files){
  string error="";foreach(var f in files)try{using(var s=File.OpenRead(f))Add(Load(s),Path.GetFileName(f));}catch(Exception e){error=Path.GetFileName(f)+"  "+e.Message;}
  Refresh();if(error!="")Info(error);
 }
 void Add(BitmapSource b,string name){
  if(b==null)return;
  if(list.Sum(x=>(long)x.image.PixelWidth*x.image.PixelHeight)+(long)b.PixelWidth*b.PixelHeight>100000000)throw new Exception("本批图片太大，请分批识别");
  list.Add(new Entry{image=b,name=name});
 }
 void Paste(){
  if(Clipboard.ContainsImage()){var b=Clipboard.GetImage();if(b.Format==PixelFormats.Bgra32)b=new FormatConvertedBitmap(b,PixelFormats.Bgr32,null,0);
   Add(b,"剪贴板");Refresh();}
  else if(Clipboard.ContainsFileDropList())Files(Clipboard.GetFileDropList().Cast<string>().ToArray());
  else Info("剪贴板中没有图片");
 }
 async void Snap(bool repeat){
  if(busy)return;if(guide!=null)guide.Close();busy=true;w.Hide();
  try{do{await Task.Delay(220);
   var rect=F.SystemInformation.VirtualScreen;
   using(var b=new D.Bitmap(rect.Width,rect.Height)){
    using(var g=D.Graphics.FromImage(b))g.CopyFromScreen(rect.Location,D.Point.Empty,rect.Size);
    using(var f=new Capture(b,rect)){f.ShowDialog();if(f.Result==null)break;Add(f.Result,"屏幕截图");}
   }
  }while(repeat);}finally{busy=false;w.Show();w.Activate();Refresh();}
 }
 void View(Entry x){
  var panel=new System.Windows.Controls.Primitives.UniformGrid();panel.Columns=x.result==null?1:2;
  foreach(var b in new[]{x.image,x.result})if(b!=null)panel.Children.Add(new Image{Source=b,Margin=new Thickness(8)});
  new Window{Owner=w,WindowStartupLocation=WindowStartupLocation.CenterOwner,Title=x.result==null?x.name:"原图   /   "+(x.note.Contains("箭头")?"分区预览":"重建预览")+"     "+x.note,Content=panel,Width=w.ActualWidth,Height=w.ActualHeight*.8}.ShowDialog();
 }
 
 void Refresh(){
  var cards=Get<WrapPanel>("cards");cards.Children.Clear();Get<Border>("empty").Visibility=list.Count==0?Visibility.Visible:Visibility.Collapsed;
  Info(list.Count+" 张图片   ·   "+(list.Count==0?"等待添加":"点击图片查看大图与结果"));
  foreach(var x in list){
   var p=new StackPanel();cards.Children.Add(new Border{Background=Brushes.White,CornerRadius=new CornerRadius(10),Padding=new Thickness(11),Margin=new Thickness(0,0,10,10),Width=216,Child=p});
   p.Children.Add(new TextBlock{ToolTip=x.name,Text=(list.IndexOf(x)+1).ToString("00")+"    "+x.name,TextTrimming=TextTrimming.CharacterEllipsis});
   var pic=new Image{Source=x.image,Height=116,Cursor=Cursors.Hand,Margin=new Thickness(0,6,0,6)};p.Children.Add(pic);pic.MouseLeftButtonUp+=(s,e)=>View(x);
   string note=x.note;
   if(x.report!=""){
    string summary=x.report.Split('\n')[0].Trim();
    note=note.Replace(summary,"").Trim();
    if(!note.Contains("箭头"))note=System.Text.RegularExpressions.Regex.Replace(note,@"(?<!\S)\d{1,3}%(?=\s|$)","").Trim();
    var detail=new Button{Content=summary+"  ›",ToolTip="查看成品与原图的差异及修改记录",FontSize=12,Margin=new Thickness(0,0,0,4),Padding=new Thickness(3,5,3,5),Foreground=summary.Contains("高置信")?Brushes.Teal:Brushes.DarkOrange};
    detail.Click+=(s,e)=>ReviewAI(x);p.Children.Add(detail);
   }
   if(note!="")p.Children.Add(new TextBlock{Text=note,ToolTip=x.note,TextTrimming=TextTrimming.CharacterEllipsis,Foreground=x.note.Contains("失败")||x.note.Contains("复核")?Brushes.DarkOrange:Brushes.Teal});
   var bar=new StackPanel{Orientation=Orientation.Horizontal,Margin=new Thickness(0,6,0,0)};p.Children.Add(bar);
   foreach(string label in new[]{"←","→","裁剪","移除"}){
    var btn=new Button{Content=label,Padding=new Thickness(6,3,6,3),FontSize=13};bar.Children.Add(btn);
    btn.Click+=(s,e)=>{int i=list.IndexOf(x);
     if(label=="移除")list.Remove(x);
     else if(label=="裁剪")Crop(x);
     else {int j=i+(label=="←"?-1:1);if(j>=0&&j<list.Count){list.RemoveAt(i);list.Insert(j,x);}}
     Refresh();};
   }
  }
 }
 void Crop(Entry x){
  var b=x.image;double ratio=Math.Min(w.ActualWidth*.9/b.PixelWidth,w.ActualHeight*.8/b.PixelHeight);
  var pic=new Image{Source=b,Stretch=Stretch.Fill,Width=ratio*b.PixelWidth,Height=ratio*b.PixelHeight,Cursor=Cursors.Cross};
  var canvas=new Canvas{Width=pic.Width,Height=pic.Height};canvas.Children.Add(pic);
  var box=new System.Windows.Shapes.Rectangle{Stroke=Brushes.Teal,StrokeThickness=2,IsHitTestVisible=false};canvas.Children.Add(box);
  var dialog=new Window{Title="框选要保留的区域 · Esc 取消",Owner=w,Content=canvas,SizeToContent=SizeToContent.WidthAndHeight,WindowStartupLocation=WindowStartupLocation.CenterOwner};
  Point a=new Point();dialog.KeyDown+=(s,e)=>{if(e.Key==Key.Escape)dialog.Close();};
  pic.MouseLeftButtonDown+=(s,e)=>{a=e.GetPosition(pic);pic.CaptureMouse();};
  pic.MouseMove+=(s,e)=>{if(pic.IsMouseCaptured){var r=new Rect(a,e.GetPosition(pic));Canvas.SetLeft(box,r.X);Canvas.SetTop(box,r.Y);box.Width=r.Width;box.Height=r.Height;}};
  pic.MouseLeftButtonUp+=(s,e)=>{if(!pic.IsMouseCaptured)return;pic.ReleaseMouseCapture();var r=Rect.Intersect(new Rect(a,e.GetPosition(pic)),new Rect(0,0,pic.Width,pic.Height));if(r.Width/ratio>5&&r.Height/ratio>5){x.image=new CroppedBitmap(b,new Int32Rect((int)(r.X/ratio),(int)(r.Y/ratio),(int)(r.Width/ratio),(int)(r.Height/ratio)));x.result=null;x.note="";x.report="";dialog.Close();}};
  dialog.ShowDialog();
 }
 static void WriteImage(BitmapSource src,string path){
  var visual=new DrawingVisual();using(var dc=visual.RenderOpen()){
   var r=new Rect(0,0,src.PixelWidth,src.PixelHeight);dc.DrawRectangle(Brushes.White,null,r);dc.DrawImage(src,r);
  }
  var rb=new RenderTargetBitmap(src.PixelWidth,src.PixelHeight,96,96,PixelFormats.Pbgra32);rb.Render(visual);
  var enc=new PngBitmapEncoder();enc.Frames.Add(BitmapFrame.Create(rb));using(var fs=File.Create(path))enc.Save(fs);
 }
 string Detect(){
  var result=DrawSearch.Scan(exe);
  return result.Count==0?null:result[0].PathName;
 }
 bool updating; int scanNo;
 async void ScanNow(){
  int token=++scanNo;
  var box=Get<ComboBox>("versions");
  box.IsEnabled=false;
  var label=Get<TextBlock>("scanLabel");
  label.Text="正在检测…";
  var manual=exe;
  var items=await Task.Run(()=>DrawSearch.Scan(manual));
  if(token!=scanNo)return;
  updating=true;
  box.Items.Clear();
  box.Items.Add(items.Count==0?"未检测到 ChemDraw，可手动指定路径":"自动选择   ·   "+items[0].PathName);
  foreach(var item in items)box.Items.Add(item);
  box.SelectedIndex=items.Count>0&&items[0].Source=="手动指定"?1:0;
  box.ToolTip=items.Count>0?String.Join(Environment.NewLine,items):"仍可导出 CDXML";
  label.Text=items.Count==0?"未检测到":items.Count+" 个安装位置";
  box.IsEnabled=true;updating=false;
 }
 bool cancel;
 async void Run(){
  if(busy){cancel=true;EndWorker();return;}
  if(list.Count==0){Info("请先添加结构式图片");return;}
  var selection=On("assist")?ai:null;
  if(selection!=null){
   selection.allowCharges=false;
   string target=selection.kind=="api"?selection.model+"\n"+selection.url:selection.exe;
   if(MessageBox.Show(w,"将 "+list.Count+" 张图交给 "+selection.Title+" 辅助识别，最多启动 "+(2*list.Count)+" 轮校对。每轮可能包含多次模型调用及工具请求。\n\n① 原图和本地初稿用于修正。\n② 原图和导出内容用于 AI 评估匹配度及差异。\n\n请确认以上内容允许外发。\n\n"+target,"确认 AI 辅助识别",MessageBoxButton.OKCancel,MessageBoxImage.Information,MessageBoxResult.Cancel)!=MessageBoxResult.OK)return;
   string cost=selection.kind=="codex"?"仅允许 ChatGPT 登录。无法保证订阅额度足够，可能消耗额外点数。":
    selection.kind=="dsh"?"DeepSeek Harness 的 headless 可能使用 API 密钥，扣除充值余额。桌面登录不代表免费。":
    selection.kind=="agy"?"无法确认 Antigravity 剩余额度和额外点数设置。":"此接口可能按量收费，本地地址也可能转发至付费服务。";
   if(MessageBox.Show(w,selection.Title+"\n"+cost+"\n\n仅本批接受可能计费并继续吗？如只允许免费或订阅内额度，请选“否”，取消 AI 辅助后本地识别。","单批计费授权",MessageBoxButton.YesNo,MessageBoxImage.Warning,MessageBoxResult.No)!=MessageBoxResult.Yes)return;
   selection.allowCharges=true;
  }
  busy=true;cancel=false;string id=Guid.NewGuid().ToString("N");
  string temp=Path.Combine(scratch,"ChemScanQuill-"+id);bool created=false;
  var go=Get<Button>("go");go.Content="取消识别";
  foreach(var n in new[]{"tools","cards","options","show","aiBar"})Get<UIElement>(n).IsEnabled=false;
  try{
   CheckFolders(dest,scratch);
   last=Directory.CreateDirectory(Path.Combine(dest,DateTime.Now.ToString("yyyyMMdd-HHmmss")+"-"+id.Substring(0,5))).FullName;
   Directory.CreateDirectory(temp);created=true;
   Refresh();Info("正在准备图片…");
   for(int i=0;i<list.Count;i++){
    list[i].note="";list[i].result=null;list[i].report="";
    WriteImage(list[i].image,Path.Combine(temp,i+".png"));await Task.Delay(5);if(cancel)return;
   }
   var cfg=new{ai=selection!=null,scheme=On("scheme"),count=list.Count,merge=On("merge"),clean=On("clean"),multi=On("multi"),@out=last};
   File.WriteAllText(Path.Combine(temp,"job.json"),new JavaScriptSerializer().Serialize(cfg));
   string rt=Path.Combine(root,"runtime");
   Info("正在加载本地模型，首次启动可能需要几十秒…");
   if(!File.Exists(Path.Combine(rt,"model.pt"))||!File.Exists(Path.Combine(rt,"python.exe")))throw new Exception("请完整解压，缺少模型或运行环境");
   var pi=new ProcessStartInfo(Path.Combine(rt,"python.exe"),"-B -W ignore -X utf8 scan.py \""+temp+"\""){
    CreateNoWindow=true,WorkingDirectory=rt,UseShellExecute=false,RedirectStandardInput=selection!=null,RedirectStandardError=true,RedirectStandardOutput=true,StandardErrorEncoding=System.Text.Encoding.UTF8};
   WorkerPaths(pi,temp);
   proc=Process.Start(pi);var log=proc.StandardError.ReadToEndAsync();
   if(selection!=null){
    aiJob=CreateJobObject(IntPtr.Zero,null);
    if(aiJob==IntPtr.Zero||!AssignProcessToJobObject(aiJob,proc.Handle)){EndWorker();throw new Exception("无法管理智能体进程，请关闭 AI 辅助后重试");}
    string settings=new JavaScriptSerializer().Serialize(selection);
    selection.allowCharges=false;
    proc.StandardInput.WriteLine(Convert.ToBase64String(System.Text.Encoding.UTF8.GetBytes(settings)));
    proc.StandardInput.Close();
   }
   string line,warn="";
   while((line=await proc.StandardOutput.ReadLineAsync())!=null){
    int i;if(int.TryParse(line,out i))Info("正在识别   "+(i+1)+" / "+list.Count+"    "+list[i].name);
    else if(selection!=null&&line.StartsWith("AI ")&&int.TryParse(line.Substring(3),out i))Info("AI 修正初稿 · "+selection.Title+"   "+(i+1)+" / "+list.Count);
    else if(selection!=null&&line.StartsWith("FINAL ")&&int.TryParse(line.Substring(6),out i))Info("AI 核对成品与原图 · "+selection.Title+"   "+(i+1)+" / "+list.Count);
    else if(line.StartsWith("CHECK")||line.StartsWith("ERROR"))warn+=line+" ";
   }
   await Task.Run(()=>proc.WaitForExit());string errors=await log;
   if(cancel)return;
   if(errors!=""||proc.ExitCode!=0)File.WriteAllText(Path.Combine(last,"诊断.txt"),"Exit "+proc.ExitCode+Environment.NewLine+errors);
   if(proc.ExitCode!=0){Info("引擎异常，请查看诊断.txt，检查 Windows x64 和 VC++ 运行库");return;}
   for(int i=0;i<list.Count;i++){
    list[i].note=File.ReadAllText(Path.Combine(temp,i+".txt"));
    string report=Path.Combine(temp,i+".ai.txt");if(File.Exists(report))list[i].report=File.ReadAllText(report);
    string file=Path.Combine(temp,i+".out.png");
    if(File.Exists(file))using(var stream=File.OpenRead(file))list[i].result=Load(stream);
   }
   Refresh();var paths=Directory.GetFiles(last,"*.cdxml").OrderBy(p=>p).ToArray();
   File.WriteAllLines(Path.Combine(last,"复核记录.txt"),new[]{warn,"分数仅供参考，请核对键级、手性与取代基"}.Concat(list.Select((x,i)=>(i+1)+"  "+x.name+"   "+x.note)),System.Text.Encoding.UTF8);
   string msg="已生成 "+paths.Length+" 个文件，"+list.Count(x=>x.note.Contains("失败"))+" 张含失败项。点击图片核对结构。";
   if(cfg.scheme&&paths.Length>0)msg="反应图 "+paths.Length+" 份。点击图片核对分区，文字见同名 TXT。";
   if(selection!=null){
    int unavailable=list.Count(x=>!x.report.StartsWith("AI 匹配 "));
    msg="导出 "+paths.Length+" 份，AI 已评估 "+(list.Count-unavailable)+" 张"+(unavailable>0?"，"+unavailable+" 张未评估":"")+"。点击卡片上的 AI 结果查看详情。";
   }
   if(warn!="")msg="部分导出异常或结构有变化，详见复核记录。";
   if(paths.Length>0&&On("open")){
    string cd=await Task.Run(()=>Detect());if(cancel)return;
    if(cd==null)msg="文件已保存。请指定 ChemDraw 路径或查看结果。";
    else foreach(string path in paths){try{using(var launched=Process.Start(new ProcessStartInfo(cd,"\""+path+"\""){UseShellExecute=false,WorkingDirectory=Path.GetDirectoryName(cd)})){} }catch(Exception err){msg="文件已保存，ChemDraw 启动失败。"+err.Message;break;}}
   }
   Info(msg);
  }catch(Exception e){Info("处理异常  "+e.Message);}
  finally{
   if(selection!=null)selection.allowCharges=false;
   if(cancel)Info("已取消，本批已写入的文件仍保留。已提交的请求请在原客户端核对。");
   EndWorker();if(proc!=null){proc.Dispose();proc=null;}
   try{if(created&&Directory.Exists(temp))Directory.Delete(temp,true);}catch{}
   busy=false;go.Content="确定并识别";
   foreach(var n in new[]{"tools","cards","options","show","aiBar"})Get<UIElement>(n).IsEnabled=true;
  }
 }
}





