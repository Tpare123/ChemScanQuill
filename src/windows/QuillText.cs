using System;
using System.IO;
using Windows.Graphics.Imaging;
using Windows.Media.Ocr;
using Windows.Storage;
using Windows.Storage.Streams;
using Windows.Globalization;

// Local Windows OCR only. Each line is one pre-segmented condition.
class QuillText {
 static T Wait<T>(Windows.Foundation.IAsyncOperation<T> op) {
  for(int i=0;i<600 && op.Status==Windows.Foundation.AsyncStatus.Started;i++)System.Threading.Thread.Sleep(20);
  return op.GetResults();
 }
 static int Main(string[] args) {
  try {
   var zh=OcrEngine.TryCreateFromLanguage(new Language("zh-Hans-CN"));
   var ocr=OcrEngine.TryCreateFromLanguage(new Language("en-US")) ?? OcrEngine.TryCreateFromUserProfileLanguages();
   if(args.Length==0){Console.WriteLine((ocr==null?"-":ocr.RecognizerLanguage.LanguageTag)+" "+(zh==null?"-":zh.RecognizerLanguage.LanguageTag));return 0;}
   if(ocr==null)ocr=zh;
   if(ocr==null)return 2;
   Console.OutputEncoding=new System.Text.UTF8Encoding(false);
   foreach(var path in args) {
    var file=Wait(StorageFile.GetFileFromPathAsync(Path.GetFullPath(path)));
    using(var stream=Wait(file.OpenAsync(FileAccessMode.Read))) {
     var decoder=Wait(BitmapDecoder.CreateAsync(stream));
     using(var bmp=Wait(decoder.GetSoftwareBitmapAsync(BitmapPixelFormat.Bgra8,BitmapAlphaMode.Ignore))) {
      var result=Wait(ocr.RecognizeAsync(bmp));
      string text=result.Text;
      if(zh!=null){
       var cn=Wait(zh.RecognizeAsync(bmp)).Text;
       if(System.Text.RegularExpressions.Regex.IsMatch(cn,@"[\u3400-\u9fff]\s*[\u3400-\u9fff]")||text.Length==0)
        text=System.Text.RegularExpressions.Regex.Replace(cn,@"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])","");
       var clean=cn.Normalize(System.Text.NormalizationForm.FormKC);
       if(clean.StartsWith(text,StringComparison.OrdinalIgnoreCase) && clean.Length>text.Length &&
          System.Text.RegularExpressions.Regex.IsMatch(clean.Substring(text.Length),@"^\s*\d+(\.\d+)?\s*%$"))
           text=clean.Replace(" %","%");
       if(System.Text.RegularExpressions.Regex.IsMatch(clean,@"\d\s*[0oO]C\b"))
           text=System.Text.RegularExpressions.Regex.Replace(text,@"(?<=\d)\s*[oO]c\b"," °C");
      }
      Console.WriteLine(text.Replace("\n"," ").Replace("\r"," "));
     }
    }
   }
   return 0;
  }catch(Exception ex){Console.Error.WriteLine(ex.Message);return 1;}
 }
}