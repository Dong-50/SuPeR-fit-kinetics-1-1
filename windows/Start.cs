using System;
using System.Diagnostics;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Globalization;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using Microsoft.Win32;
using Line = System.Windows.Shapes.Line;
using Polyline = System.Windows.Shapes.Polyline;

public sealed partial class Start {
    public class Curve {
        public int id {get;set;}
        public int? cycle {get;set;}
        public double concentration {get;set;}
        public int points {get;set;}
        public double[][] xy {get;set;}
        public bool chosen = true;
    }
    public class Channel {
        public int number {get;set;}
        public string name {get;set;}
        public Curve[] curves {get;set;}
        public bool active = true;
        public int[] Picks() {
            return curves.Where(c => active && c.chosen).Select(c => c.id).ToArray();
        }
        public bool Valid() {
            var levels = curves.Where(c => c.chosen).Select(c => c.concentration).Distinct().ToArray();
            return levels.Length >= 2 && levels.All(c => c > 0);
        }
    }
    public class Document {
        public Channel[] channels {get;set;}
        public string token {get;set;}
    }

    static string App;
    static readonly string[] Colors = {"Trace1","Trace2","Trace3","Trace4","Trace5","Trace6","Trace7","Trace8","Trace9","Trace10"};
    static readonly JavaScriptSerializer Json = new JavaScriptSerializer { MaxJsonLength=67108864 };
    static Brush Key(Curve c) { return Ink(Colors[(c.id-1) % Colors.Length]); }

    public readonly Window Win;
    readonly Canvas plot;
    readonly StackPanel rows, channels;
    readonly CheckBox trim, cover, deep;
    readonly ComboBox exportMode;
    string scope="all";
    bool preferredCover=true, preferredDeep, preferredTrim;
    readonly DispatcherTimer timer = new DispatcherTimer { Interval=TimeSpan.FromSeconds(1) };
    readonly Stopwatch clock = new Stopwatch();
    Document doc;
    Channel current;
    string source, output, activity;
    bool busy, fitting, writing, closing;
    bool English;
    string L(string zh,string en) { return English?en:zh; }
    string Lang { get { return English?"en":"zh"; } }
    static string LanguagePath {
        get { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"SuPeRFit","language.txt"); }
    }
    static bool PreferredEnglish() {
        try {
            if(File.Exists(LanguagePath)) return File.ReadAllText(LanguagePath).Trim()=="en";
        } catch(IOException) { } catch(UnauthorizedAccessException) { }
        return CultureInfo.CurrentUICulture.TwoLetterISOLanguageName!="zh";
    }
    void SetLanguage(bool english,bool remember) {
        if(busy) return;
        English=english;
        var theme=Btn("Theme");
        theme.Content=Light?"\uE708":"\uE706";
        theme.ToolTip=Light?L("切换至黑金主题","Switch to dark theme"):L("切换至浅色主题","Switch to light theme");
        System.Windows.Automation.AutomationProperties.SetName(theme,(string)theme.ToolTip);
        Get<RadioButton>(english?"En":"Zh").IsChecked=true;
        if(remember) {
            try {
                Directory.CreateDirectory(Path.GetDirectoryName(LanguagePath));
                File.WriteAllText(LanguagePath,Lang);
            } catch(IOException) { } catch(UnauthorizedAccessException) { }
        }
        Win.FontFamily=new FontFamily(L("Microsoft YaHei UI, Segoe UI","Segoe UI, Microsoft YaHei UI"));
        Caption("Local",L("仅限非商业用途  ·  本机运行","Non-commercial use only  ·  Offline"));
        Caption("Welcome",L("打开动力学评估报告","Open a kinetics report"));
        Caption("Intro",L("拖入 Insight 导出的 PowerPoint，保留可编辑曲线和样品表","Drop an Insight PowerPoint export with editable sensorgrams and the sample table."));
        Caption("ChannelHeader",L("通道","Channels"));
        Caption("ResponseHeader",L("响应 (RU)","Response (RU)"));
        Caption("CurveHeader",L("曲线","Curve"));
        Caption("CycleHeader",L("周期","Cycle"));
        Caption("ConcHeader",L("浓度 (nM)","Conc. (nM)"));
        var mode=L("拟合策略","Strategy");
        Caption("ModeHeader",mode);
        System.Windows.Automation.AutomationProperties.SetName(exportMode,mode);
        string[] names={L("全部策略","All strategies"),L("默认初值","Default starts"),
                        L("多初值","Multiple starts"),L("允许固定速率","Allow fixed rate")};
        string[] hints={L("比较三种策略的结果。","Compare all three strategies."),
                        L("使用默认初值，同时拟合 ka 和 kd。","Fit ka and kd together from the default initial values."),
                        L("尝试多组初值，同时拟合 ka 和 kd。","Fit ka and kd together from multiple starting points."),
                        L("同时拟合两项速率，或固定其中一项。","Fit both rates or hold either ka or kd constant.")};
        for(int i=0;i<names.Length;i++) {
            var item=(ComboBoxItem)exportMode.Items[i];
            item.Content=names[i]; item.ToolTip=hints[i];
        }
        Btn("Choose").Content=L("选择 PPTX","Choose PPTX");
        Btn("Replace").Content=L("更换文件","Change file");
        Btn("All").Content=L("全选","Select all");
        Btn("Clear").Content=L("清空","Clear");
        Btn("Manual").Content=L("手动拟合","Manual fit");
        Btn("Manual").ToolTip=L("为当前通道单独设定初值、参数约束和曲线。","Choose curves, initial values and constraints for the current channel.");
        Btn("Folder").Content=L("打开目录","Open folder");
        Btn("Open").Content=L("打开报告","Open report");
        cover.Content=L("全面寻优","Full search");
        cover.ToolTip=L("覆盖参数组合并尝试其他初值。关闭后同时停用深度搜索。","Cover parameter combinations and try additional starting points. Required for deep search.");
        deep.Content=L("深度搜索","Deep search");
        deep.ToolTip=L("对未通过三项质控的组合追加试算。","Retry combinations without a fit that passes all three QC checks.");
        trim.ToolTip=L("去除进样开始和结束时的时间窗口","Exclude intervals around injection boundaries.");
        if(doc!=null) {
            var channelScroll=Get<ScrollViewer>("ChannelScroll");
            var curveScroll=Get<ScrollViewer>("CurveScroll");
            var c=channelScroll.VerticalOffset; var y=curveScroll.VerticalOffset;
            BuildChannels(); Switch(current);
            channelScroll.ScrollToVerticalOffset(c); curveScroll.ScrollToVerticalOffset(y);
        }
        Work(null);
        string problem=Problem();
        if(Done) Status(File.Exists(output)?L("拟合完成","Fit complete"):L("拟合已完成，原报告可能已移动。","Fit complete. The report may have moved."),!File.Exists(output));
        else Status(doc!=null && problem!=null?problem:DefaultStatus(),doc!=null && problem!=null);
    }
    string DefaultStatus() {
        return L("一键拟合后自动保存并打开报告","One-click fit saves and opens the report automatically.");
    }
    Process worker;
    sealed class Selection {
        readonly bool[] active;
        readonly int[][] chosen;
        public Selection(Document doc) {
            active=doc.channels.Select(ch=>ch.active).ToArray();
            chosen=doc.channels.Select(ch=>ch.curves.Where(c=>c.chosen).Select(c=>c.id).ToArray()).ToArray();
        }
        public void Restore(Document doc) {
            for(int i=0;i<doc.channels.Length;i++) {
                var ch=doc.channels[i];
                ch.active=active[i];
                foreach(var c in ch.curves) c.chosen=chosen[i].Contains(c.id);
            }
        }
    }
    Selection editable;
    sealed class Completed {
        public string file;
        public Selection selection;
        public bool cover, deep, trim;
    }
    readonly Dictionary<string,Completed> finished=new Dictionary<string,Completed>(StringComparer.OrdinalIgnoreCase);
    readonly Action<string> openReport;
    double[] weights;
    double anchorWork, anchorTime, finishAt;
    int hover;

    T Get<T>(string id) where T:FrameworkElement { return (T)Win.FindName(id); }
    Button Btn(string id) { return Get<Button>(id); }
    void Visible(string id, bool show) { Get<FrameworkElement>(id).Visibility=show?Visibility.Visible:Visibility.Collapsed; }
    void Caption(string id, string text) { Get<TextBlock>(id).Text=text; }

    public Start() : this(OpenInShell) { }
    public Start(Action<string> openReport) {
        this.openReport=openReport;
        var asm=typeof(Start).Assembly;
        using(var stream=asm.GetManifestResourceStream("Window.xaml"))
            Win=(Window)System.Windows.Markup.XamlReader.Load(stream);
        var github=(System.Windows.Documents.Hyperlink)Win.FindName("GitHubLink");
        github.ToolTip=github.NavigateUri.AbsoluteUri;
        github.RequestNavigate+=delegate(object sender, System.Windows.Navigation.RequestNavigateEventArgs e) {
            e.Handled=true;
            try { OpenInShell(github.NavigateUri.AbsoluteUri); }
            catch(Exception ex) { Status(ex.Message,true); }
        };
        using(var stream=asm.GetManifestResourceStream("Logo.ico")) {
            if(stream!=null) {
                var icon=new IconBitmapDecoder(stream,BitmapCreateOptions.PreservePixelFormat,BitmapCacheOption.OnLoad);
                Win.Icon=icon.Frames.First();
                Get<Image>("Logo").Source=icon.Frames.OrderBy(f=>Math.Abs(f.PixelWidth-96)).First();
            } else Visible("Logo",false);
        }
        Win.MinWidth=Math.Min(Win.MinWidth,SystemParameters.WorkArea.Width);
        Win.MinHeight=Math.Min(Win.MinHeight,SystemParameters.WorkArea.Height);
        Win.Width=Math.Min(Win.Width,SystemParameters.WorkArea.Width);
        Win.Height=Math.Min(Win.Height,SystemParameters.WorkArea.Height);
        channels=Get<StackPanel>("Channels");
        rows=Get<StackPanel>("Rows");
        plot=Get<Canvas>("Plot");
        trim=Get<CheckBox>("Remove");
        cover=Get<CheckBox>("Cover");
        deep=Get<CheckBox>("Deep");
        exportMode=Get<ComboBox>("ExportMode");
        exportMode.SelectionChanged+=delegate { ChangeScope(); };
        trim.Click+=delegate { Changed(); };
        cover.Unchecked+=delegate { deep.IsChecked=false; };
        deep.Checked+=delegate { cover.IsChecked=true; SearchHint(); };
        deep.Unchecked+=delegate { SearchHint(); };
        plot.SizeChanged+=delegate { Draw(); };
        Btn("Choose").Click+=Choose;
        Btn("Replace").Click+=Choose;
        Btn("All").Click+=delegate { SelectAll(true); };
        Btn("Clear").Click+=delegate { SelectAll(false); };
        Btn("Fit").Click+=async delegate { await Generate(); };
        Btn("Open").Click+=delegate { ShowOutput(false); };
        Btn("Folder").Click+=delegate { ShowOutput(true); };
        Win.SizeChanged+=delegate {
            bool wide=Win.ActualWidth>=855;
            Visible("Dot",wide);
            Visible("Local",wide);
        };
        Win.PreviewDragOver+=(s,e)=>{
            e.Effects=!busy && e.Data.GetDataPresent(DataFormats.FileDrop)?DragDropEffects.Copy:DragDropEffects.None;
            e.Handled=true;
        };
        Win.Drop+=async (s,e)=>{
            string[] paths=e.Data.GetData(DataFormats.FileDrop) as string[];
            if(busy || paths==null) return;
            if(paths.Length!=1) { Status(L("请一次拖入一个文件。","Drop one file at a time."),true); return; }
            await LoadFile(paths[0]);
        };
        Btn("Manual").Click+=delegate {
            OpenManual();
        };
        Get<RadioButton>("En").Click+=delegate { if(!English) SetLanguage(true,true); };
        Get<RadioButton>("Zh").Click+=delegate { if(English) SetLanguage(false,true); };
        Btn("Theme").Click+=delegate { SetTheme(!Light,true); };
        Light=ReadTheme();
        Palette(Win);
        SetLanguage(PreferredEnglish(),false);
        timer.Tick+=delegate { UpdateTime(); };
        Win.Closing+=delegate { Stop(); };
    }

    void Stop() {
        closing=true;
        timer.Stop();
        TerminateWorker();
    }
    void TerminateWorker() {
        var child=worker;
        worker=null;
        if(child==null) return;
        try { if(!child.HasExited) child.Kill(); }
        catch(InvalidOperationException) { }
        catch(System.ComponentModel.Win32Exception) { }
    }
    string SavePage(string line) {
        if(!line.StartsWith("@page ",StringComparison.Ordinal))
            throw new InvalidDataException(L("没有收到完整报告。","No complete report was received."));
        byte[] bytes=Convert.FromBase64String(line.Substring(6));
        if(bytes.Length<32 || !Encoding.ASCII.GetString(bytes,0,15).Equals("<!doctype html>",StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException(L("报告内容不完整。","The report is incomplete."));
        string dir=Path.GetDirectoryName(source), name=Path.GetFileNameWithoutExtension(source);
        string staged=Path.Combine(dir,".superfit-"+Guid.NewGuid().ToString("N")+".tmp");
        bool created=false;
        try {
            using(var file=File.Open(staged,FileMode.CreateNew,FileAccess.Write,FileShare.None)) {
                created=true; file.Write(bytes,0,bytes.Length);
            }
            for(int i=1;i<=10000;i++) {
                string dest=Path.Combine(dir,name+(i==1?"":" ("+i+")")+".html");
                try { File.Move(staged,dest); created=false; return dest; }
                catch(IOException) { if(!File.Exists(dest)) throw; }
            }
            throw new IOException(L("同名报告过多，请使用其他文件名。","Too many reports have this name. Rename the input file."));
        } finally {
            if(created) File.Delete(staged);
        }
    }
    string InputKey() { return source+"\n"+doc.token+"\n"+scope; }
    bool Done { get { return doc!=null && finished.ContainsKey(InputKey()); } }
    bool DefaultOnly { get { return scope=="default"; } }
    void SearchHint() {
        Visible("DeepHint",!busy && !Done && (DefaultOnly || deep.IsChecked==true));
        Caption("DeepHint",DefaultOnly?L("仅试 54 种默认组合","Default starts only"):L("深度搜索用时较长","Deep search takes longer"));
    }
    void RememberOptions() {
        if(Done) return;
        if(doc!=null) editable=new Selection(doc);
        preferredTrim=trim.IsChecked==true;
        if(DefaultOnly) return;
        preferredCover=cover.IsChecked==true;
        preferredDeep=deep.IsChecked==true;
    }
    void ChangeScope() {
        var item=exportMode.SelectedItem as ComboBoxItem;
        if(busy || item==null) return;
        RememberOptions();
        scope=(string)item.Tag;
        RestoreScope();
        Work(null);
    }
    void RestoreScope() {
        Completed previous=null;
        if(doc!=null) finished.TryGetValue(InputKey(),out previous);
        trim.IsChecked=previous==null?preferredTrim:previous.trim;
        cover.IsChecked=!DefaultOnly && (previous==null?preferredCover:previous.cover);
        deep.IsChecked=!DefaultOnly && (previous==null?preferredDeep:previous.deep);
        output=null;
        Visible("Open",false); Visible("Folder",false);
        if(doc==null) { Status(DefaultStatus(),false); return; }
        var selection=previous==null?editable:previous.selection;
        if(selection!=null) selection.Restore(doc);
        BuildChannels();
        Get<ScrollViewer>("ChannelScroll").ScrollToHome();
        Switch(doc.channels.FirstOrDefault(c=>c.active)??doc.channels[0]);
        if(previous==null) Changed();
        else if(File.Exists(previous.file)) {
            output=previous.file;
            ShowLinks();
            Status(L("该文件已完成本范围的拟合。","Fit complete for this strategy."),false);
        } else Status(L("拟合已完成，原报告可能已移动。","Fit complete. The report may have moved."),true);
    }
    void ShowLinks() {
        Visible("Open",true); Visible("Folder",true);
        Btn("Open").ToolTip=output;
    }
    static Process Worker(string[] args, bool gui) {
        var exe=Path.Combine(App,"python.exe");
        if(!File.Exists(exe) || !File.Exists(Path.Combine(App,"runner.py")))
            throw new FileNotFoundException("本机运行文件缺失，请重启程序。 / Missing runtime files. Restart SuPeR fit.");
        var cmd=new StringBuilder("-I -B -u -X utf8 runner.py");
        foreach(var arg in args) {
            if(arg.Contains("\"")) throw new ArgumentException("文件名含引号。 / Invalid quote in file name.");
            cmd.Append(" \"").Append(arg).Append('"');
        }
        var info=new ProcessStartInfo(exe,cmd.ToString()) {
            WorkingDirectory=App, UseShellExecute=false, CreateNoWindow=true,
            RedirectStandardInput=gui, RedirectStandardOutput=gui, RedirectStandardError=gui
        };
        if(gui) { info.StandardOutputEncoding=Encoding.UTF8; info.StandardErrorEncoding=Encoding.UTF8; }
        return new Process { StartInfo=info };
    }
    async Task<string> Run(string[] args,string input) {
        if(App==null) {
            var previous=activity;
            activity=L("正在准备本机运行环境","Preparing the local runtime"); UpdateTime();
            App=await Task.Run(()=>Bundle.Prepare());
            activity=previous; UpdateTime();
        }
        if(closing) throw new OperationCanceledException();
        using(var proc=Worker(args,true)) {
            proc.Start();
            worker=proc;
            try {
                var err=proc.StandardError.ReadToEndAsync();
                if(input!=null) {
                    byte[] data=Encoding.UTF8.GetBytes(input+"\n");
                    await proc.StandardInput.BaseStream.WriteAsync(data,0,data.Length);
                }
                proc.StandardInput.Close();
                string line, last="";
                while((line=await proc.StandardOutput.ReadLineAsync())!=null) {
                    if(input!=null && (line.StartsWith("@progress ",StringComparison.Ordinal) || line=="@writing")) {
                        ProgressLine(line);
                        continue;
                    }
                    if(line.Length>0) last=line;
                }
                string error=(await err).Trim();
                await Task.Run(()=>proc.WaitForExit());
                if(proc.ExitCode!=0) throw new InvalidOperationException(error.Length>0?error.Split('\n').Last():L("无法完成计算，请检查文件及运行目录。","Fit failed. Check the file and working directory."));
                worker=null;
                if(closing) throw new OperationCanceledException();
                return input==null?last:SavePage(last);
            } finally { TerminateWorker(); }
        }
    }
    string Duration(double seconds) {
        int n=(int)Math.Ceiling(Math.Max(0,seconds));
        if(English) {
            if(n<60) return n+" s";
            if(n<3600) return (n/60)+" min "+(n%60)+" s";
            return (n/3600)+" h "+((n/60)%60)+" min";
        }
        if(n<60) return n+" 秒";
        if(n<3600) return (n/60)+" 分 "+(n%60)+" 秒";
        return (n/3600)+" 小时 "+((n/60)%60)+" 分";
    }
    void ProgressLine(string line) {
        var bar=Get<ProgressBar>("Progress");
        if(line=="@writing") {
            writing=true; activity=L("正在保存报告","Saving report");
            bar.Value=100; bar.IsIndeterminate=true;
        } else {
            string[] parts=line.Split(' ');
            if(parts.Length!=6) return;
            int index=int.Parse(parts[1]), total=int.Parse(parts[2]), number=int.Parse(parts[3]);
            int count=int.Parse(parts[4]), limit=int.Parse(parts[5]);
            if(limit<1 || count<0 || count>limit || index<1 || index>total || total!=weights.Length) return;
            activity=L("正在寻找最优拟合","Finding the best fit")+"   ·   Ch "+number+L("   ·   通道 ","   ·   Channel ")+index+"/"+total+L("   ·   试算 ","   ·   Trial ")+count+"/"+limit;
            double fraction=(weights.Take(index-1).Sum()+weights[index-1]*count/limit)/weights.Sum();
            bar.IsIndeterminate=100*fraction+0.01<bar.Value;
            bar.Value=Math.Max(bar.Value,Math.Min(99.9,100*fraction));
            double elapsed=clock.Elapsed.TotalSeconds;
            if(anchorTime<0 && count>0) {
                anchorTime=elapsed; anchorWork=fraction;
            } else if(anchorTime>=0 && elapsed-anchorTime>=0.45 && fraction>anchorWork && (count>=20 || index>1)) {
                double left=(elapsed-anchorTime)*(1-fraction)/(fraction-anchorWork);
                double next=elapsed+left;
                finishAt=finishAt<0 || left<3 ? next : finishAt*0.8+next*0.2;
            }
        }
        UpdateTime();
    }
    void UpdateTime() {
        double seconds=clock.Elapsed.TotalSeconds;
        if(!fitting) { Status(activity+"   ·   "+(int)seconds+" s",false); return; }
        string remaining=finishAt<0?L("正在估算剩余时间","Estimating time remaining"):finishAt<=seconds+1?L("正在更新剩余时间","Updating estimate"):L("预计剩余约 ","Time left ≈ ")+Duration(finishAt-seconds);
        Status(activity,false);
        Caption("Estimate",L("已用 ","Elapsed ")+Duration(Math.Floor(seconds))+"   ·   "+(writing?L("保存后将自动打开网页","The report will open after saving"):remaining));
    }
    void Status(string msg,bool error) {
        var label=Get<TextBlock>("Status");
        label.Text=msg;
        label.ToolTip=msg;
        label.Foreground=Ink(error?"Error":"Secondary");
    }
    void Work(string text,bool fit=false) {
        busy=text!=null; fitting=fit; writing=false;
        Btn("Replace").IsEnabled=Btn("Choose").IsEnabled=!busy;
        exportMode.IsEnabled=!busy;
        Get<StackPanel>("Language").IsEnabled=Btn("Theme").IsEnabled=!busy;
        Btn("Manual").IsEnabled=!busy && current!=null;
        trim.IsEnabled=!busy && !Done;
        cover.IsEnabled=deep.IsEnabled=trim.IsEnabled && !DefaultOnly;
        trim.Opacity=trim.IsEnabled?1:0.55;
        cover.Opacity=deep.Opacity=cover.IsEnabled?1:0.55;
        Visible("Options",!fit);
        Visible("Cover",!fit);
        Visible("Deep",!fit);
        SearchHint();
        Visible("Progress",busy);
        Visible("Estimate",fit);
        Visible("Remove",!fit);
        if(busy) {
            output=null;
            Visible("Open",false); Visible("Folder",false);
            Get<ProgressBar>("Progress").IsIndeterminate=true;
            Get<ProgressBar>("Progress").Value=0;
            anchorTime=finishAt=-1; anchorWork=0;
            activity=text; clock.Restart(); UpdateTime(); timer.Start();
        } else { timer.Stop(); clock.Stop(); }
        Btn("Fit").IsEnabled=!busy && !Done && Problem()==null;
        Btn("Fit").Content=Done?L("已完成","Completed"):fit?L("拟合中…","Fitting…"):L("一键拟合","One-click fit");
        Btn("Fit").Background=Done?Ink("Disabled"):(Brush)Win.FindResource("Champagne");
        Btn("Fit").BorderBrush=Ink(Done?"Disabled":"Accent");
        Caption("ChannelHint",fit || Done?L("点击通道名查看曲线","Click a channel to view its curves."):L("取消勾选可跳过本通道","Uncheck to skip."));
        if(doc!=null) Refresh();
    }
    async void Choose(object sender,RoutedEventArgs e) {
        var dlg=new OpenFileDialog { Filter="PowerPoint (*.pptx)|*.pptx", Title=L("选择含可编辑曲线的 PPTX","Select a PPTX with editable sensorgrams") };
        if(dlg.ShowDialog(Win)==true) await LoadFile(dlg.FileName);
    }
    public async Task LoadFile(string path) {
        if(busy) return;
        RememberOptions();
        Work(L("正在读取曲线","Loading sensorgrams"));
        try {
            path=Path.GetFullPath(path);
            var line=await Run(new[]{path,"--inspect-curves","--lang",Lang},null);
            var parsed=await Task.Run(()=>Json.Deserialize<Document>(line));
            if(parsed==null || parsed.channels==null || parsed.channels.Length==0) throw new InvalidDataException(L("未找到有效通道。","No usable channels found."));
            if(doc==null || doc.token!=parsed.token || !String.Equals(source,path,StringComparison.OrdinalIgnoreCase)) editable=null;
            source=path; doc=parsed;
            Caption("Ext",Path.GetExtension(path).TrimStart('.').ToUpperInvariant());
            Caption("Filename",Path.GetFileName(path));
            Get<TextBlock>("Filename").ToolTip=path;
            Visible("Empty",false); Visible("Editor",true);
            RestoreScope();
        } catch(Exception ex) {
            doc=null; current=null; source=null; editable=null;
            rows.Children.Clear(); channels.Children.Clear(); plot.Children.Clear();
            Visible("Editor",false); Visible("Empty",true);
            Status(ex.Message,true);
        } finally { Work(null); }
    }
    public async Task Generate() {
        if(closing || busy || Done || Problem()!=null) return;
        RememberOptions();
        weights=doc.channels.Where(ch=>ch.active).Select(ch=>ch.curves.Where(c=>c.chosen).Sum(c=>(double)c.points)).ToArray();
        Work(L("正在寻找最优拟合","Finding the best fit"),true);
        try {
            var request=new {token=doc.token,selected=doc.channels.Select(ch=>ch.Picks()).ToArray()};
            var args=new List<string> {source,"--select-stdin","--progress","--pipe-page","--lang",Lang,"--theme",Light?"light":"dark"};
            if(trim.IsChecked==true) args.Add("--remove");
            if(scope!="all") args.AddRange(new[]{"--export",scope});
            if(!DefaultOnly && cover.IsChecked==true) args.Add("--cover");
            if(!DefaultOnly && deep.IsChecked==true) args.AddRange(new[]{"--refine","320"});
            var path=await Run(args.ToArray(),Json.Serialize(request));
            if(!File.Exists(path) || Path.GetExtension(path)!=".html" || !String.Equals(Path.GetDirectoryName(path),Path.GetDirectoryName(source),StringComparison.OrdinalIgnoreCase)) throw new IOException("没有找到生成的网页。");
            output=path;
            finished[InputKey()]=new Completed {file=path,selection=editable,
                cover=cover.IsChecked==true, deep=deep.IsChecked==true, trim=trim.IsChecked==true};
            ShowLinks();
            Status(L("拟合完成   ·   ","Fit complete   ·   ")+clock.Elapsed.TotalSeconds.ToString("0.0")+" s",false);
        } catch(Exception ex) { Status(ex.Message,true); }
        finally { Work(null); }
        if(!closing && output!=null) ShowOutput(false);
    }
    static void OpenInShell(string path) {
        Process.Start(new ProcessStartInfo(path) { UseShellExecute=true });
    }
    void ShowOutput(bool folder) {
        try {
            if(folder) OpenInShell(Path.GetDirectoryName(output));
            else if(File.Exists(output)) openReport(output);
            else Status(L("报告可能已移动，请打开目录查看。","Report may have moved. Check its folder."),true);
        } catch(Exception ex) {
            Status(folder?L("未能打开目录。","Could not open the folder."):L("网页已保存，请打开目录查看。","Report saved. Open the folder to view it."),true);
            Get<TextBlock>("Status").ToolTip=ex.Message;
        }
    }
    string Problem() {
        if(doc==null) return L("请先选择文件。","Choose a file first.");
        if(!doc.channels.Any(ch=>ch.active)) return L("请至少勾选一个通道。","Select at least one channel.");
        var invalid=doc.channels.FirstOrDefault(ch=>ch.active && !ch.Valid());
        return invalid==null?null:L("通道 "+invalid.number+" 需要至少两个不同的正浓度。","Channel "+invalid.number+" requires two distinct positive concentrations.");
    }
    void Changed() {
        output=null;
        Visible("Open",false); Visible("Folder",false);
        string problem=Problem();
        Btn("Fit").IsEnabled=!busy && !Done && problem==null;
        Status(problem??DefaultStatus(),problem!=null && doc!=null);
        if(doc!=null) Refresh();
    }
    static TextBlock Text(string text,double size,string key) {
        return new TextBlock {Text=text,FontSize=size,Foreground=Ink(key),VerticalAlignment=VerticalAlignment.Center};
    }
    void BuildChannels() {
        channels.Children.Clear();
        foreach(Channel ch in doc.channels) {
            var tick=new CheckBox {IsChecked=ch.active,ToolTip=L("勾选时参与拟合","Include in automatic fitting")};
            var label=Text("Ch "+ch.number,14,"Heading");
            label.FontWeight=FontWeights.SemiBold;
            var count=Text("",12,"Secondary");
            count.HorizontalAlignment=HorizontalAlignment.Right;
            var content=new Grid();
            content.Children.Add(label);
            content.Children.Add(count);
            var item=new Button { Content=content, Style=(Style)Win.FindResource("Link"),
                Padding=new Thickness(0,9,1,9), ToolTip=ch.name, HorizontalContentAlignment=HorizontalAlignment.Stretch };
            content.Width=82;
            var host=new DockPanel();
            host.Children.Add(tick); host.Children.Add(item);
            var tile=new Border { Child=host, Padding=new Thickness(10,4,7,4), Margin=new Thickness(0,0,0,4),
                CornerRadius=new CornerRadius(8), Tag=count };
            channels.Children.Add(tile);
            item.Click+=delegate { Switch(ch); };
            tick.Click+=delegate {
                if(busy || Done) { tick.IsChecked=ch.active; return; }
                ch.active=tick.IsChecked==true;
                if(ch.active) Switch(ch);
                Changed();
            };
        }
    }
    void Switch(Channel ch) {
        current=ch; hover=0;
        string label=L("通道 ","Channel ")+ch.number;
        string compact=ch.name.Replace(" ","").ToLowerInvariant();
        if(compact!="ch"+ch.number && compact!="通道"+ch.number && compact!="channel"+ch.number)
            label+="   ·   "+ch.name;
        Caption("Title",label);
        Get<TextBlock>("Title").ToolTip=ch.name;
        rows.Children.Clear();
        foreach(Curve curve in ch.curves) {
            var detail=new Grid {Width=190,Height=42,HorizontalAlignment=HorizontalAlignment.Left};
            var swatch=new Border { Width=13, Height=4, CornerRadius=new CornerRadius(2), Background=Key(curve), HorizontalAlignment=HorizontalAlignment.Left };
            detail.Children.Add(swatch);
            var name=Text(curve.id.ToString(),13,"Text");
            name.Margin=new Thickness(19,0,0,0);
            detail.Children.Add(name);
            var cycle=Text(curve.cycle.HasValue?curve.cycle.Value.ToString():"—",13,"Secondary");
            cycle.Margin=new Thickness(52,0,0,0);
            detail.Children.Add(cycle);
            string value=(curve.concentration*1e9).ToString("G6",CultureInfo.InvariantCulture);
            var level=Text(value,13,"Text");
            level.HorizontalAlignment=HorizontalAlignment.Right;
            level.FontWeight=FontWeights.SemiBold;
            detail.Children.Add(level);
            var box=new CheckBox { IsChecked=curve.chosen, Content=detail, Margin=new Thickness(15,0,0,0),
                ToolTip=L("曲线 ","Curve ")+curve.id+"   ·   "+(curve.concentration*1e9).ToString("G12")+" nM   ·   "+curve.points+L(" 点"," points") };
            var tile=new Border { Child=box, Background=Brushes.Transparent, BorderBrush=Ink("Edge"), BorderThickness=new Thickness(0,0,0,1) };
            ToolTipService.SetShowOnDisabled(box,true);
            box.Click+=delegate {
                if(busy || Done) { box.IsChecked=curve.chosen; return; }
                curve.chosen=box.IsChecked==true; Changed();
            };
            tile.MouseEnter+=delegate { hover=curve.id; tile.Background=Ink("Hover"); Draw(); };
            tile.MouseLeave+=delegate { hover=0; tile.Background=Brushes.Transparent; Draw(); };
            rows.Children.Add(tile);
        }
        Get<ScrollViewer>("CurveScroll").ScrollToHome();
        Refresh();
    }
    void SelectAll(bool select) {
        if(busy || Done) return;
        foreach(var c in current.curves) c.chosen=select;
        Switch(current);
        Changed();
    }
    void Refresh() {
        int count=0, n=0;
        for(int i=0;i<doc.channels.Length;i++) {
            Channel ch=doc.channels[i];
            var tile=(Border)channels.Children[i];
            ((DockPanel)tile.Child).Children[0].IsEnabled=!busy && !Done;
            int used=ch.Picks().Length;
            if(ch.active) { count+=used; n++; }
            tile.Background=Ink(ch==current?"Active":"Surface");
            ((TextBlock)tile.Tag).Text=ch.active?used+" / "+ch.curves.Length:L("跳过","Skip");
        }
        Caption("Summary",n+" / "+doc.channels.Length+L(" 个通道   ·   "," channels   ·   ")+count+L(" 条曲线"," curves"));
        Caption("Selected",current.active?L("已选 ","")+current.Picks().Length+" / "+current.curves.Length+L(" 条曲线"," selected"):L("已跳过","Skipped"));
        Caption("Hint",Done?L("已完成拟合，可切换通道查看本次选择。","Fit complete. Switch channels to review the selected curves."):fitting?L("本次选择已锁定。可切换通道、滚动列表或悬停查看曲线。","Selection locked. You can switch channels, scroll or hover over curves."):!current.active?L("本通道不参与拟合。重新勾选通道可恢复之前的选择。","This channel is skipped. Check it to restore your selection."):
            !current.Valid()?L("请至少选择两个不同的正浓度，或在左侧取消勾选本通道。","Select two distinct positive concentrations or skip this channel."):L("悬停查看对应曲线，浅灰色曲线不参与拟合。","Hover over a row to highlight its curve. Gray curves are excluded."));
        Btn("All").IsEnabled=Btn("Clear").IsEnabled=current.active && !busy && !Done;
        for(int i=0;i<current.curves.Length;i++) {
            var tile=(Border)rows.Children[i];
            tile.Child.IsEnabled=current.active && !busy && !Done;
            tile.Opacity=current.active && current.curves[i].chosen?1:0.60;
        }
        Draw();
    }
    void Label(string text,double x,double y,double anchor) {
        var label=Text(text,11.5,"Axis");
        label.Measure(new Size(double.PositiveInfinity,double.PositiveInfinity));
        Canvas.SetLeft(label,Math.Min(plot.ActualWidth-label.DesiredSize.Width,Math.Max(0,x-anchor*label.DesiredSize.Width)));
        Canvas.SetTop(label,y);
        plot.Children.Add(label);
    }
    void Rule(double x,double y,double endX,double endY) {
        plot.Children.Add(new Line { X1=x, Y1=y, X2=endX, Y2=endY, Stroke=Ink("Rule"), StrokeThickness=1 });
    }
    static double Interval(double range,int steps) {
        double raw=range/steps, unit=Math.Pow(10,Math.Floor(Math.Log10(raw)));
        return (raw<=unit?1:raw<=2*unit?2:raw<=2.5*unit?2.5:raw<=5*unit?5:10)*unit;
    }
    static string Tick(double value,double step) {
        return (Math.Abs(value)<step*1e-7?0:value).ToString("G5",CultureInfo.InvariantCulture);
    }
    void Draw() {
        plot.Children.Clear();
        bool compact=plot.ActualHeight<100;
        double left=45,right=plot.ActualWidth-14,top=compact?6:10,bottom=plot.ActualHeight-(compact?24:45);
        if(current==null || right-left<70 || bottom-top<20) return;
        var points=current.curves.SelectMany(c=>c.xy).ToArray();
        double x0=points.Min(p=>p[0]),x1=points.Max(p=>p[0]);
        double y0=Math.Min(0,points.Min(p=>p[1])),y1=Math.Max(0,points.Max(p=>p[1]));
        if(x1<=x0) x1=x0+1;
        if(y1<=y0) y1=y0+1;
        double margin=0.045*(y1-y0);
        double dy=Interval(y1-y0,bottom<150?2:5);
        y0-=margin; y1+=margin;
        double dx=Interval(x1-x0,right<350?4:6);
        Func<double,double> X=v=>left+(right-left)*(v-x0)/(x1-x0);
        Func<double,double> Y=v=>bottom-(bottom-top)*(v-y0)/(y1-y0);
        for(int i=0;i<=10;i++) {
            double val=(Math.Ceiling(y0/dy)+i)*dy;
            if(val>y1+dy*0.001) break;
            Rule(left,Y(val),right,Y(val)); Label(Tick(val,dy),left-9,Y(val)-8,1);
        }
        Rule(left,top,left,bottom); Rule(left,bottom,right,bottom);
        for(int i=0;i<=10;i++) {
            double val=(Math.Ceiling(x0/dx)+i)*dx;
            if(val>x1+dx*0.001) break;
            Rule(X(val),bottom,X(val),bottom+4); Label(Tick(val,dx),X(val),bottom+6,0.5);
        }
        if(!compact) Label(L("时间 (s)","Time (s)"),(left+right)*0.5,bottom+25,0.5);
        foreach(var c in current.curves.OrderBy(c=>c.id==hover?2:c.chosen?1:0)) {
            bool highlight=c.id==hover, chosen=current.active && c.chosen;
            var path=new Polyline { Stroke=chosen?Key(c):Ink(highlight?"MutedFocus":"MutedCurve"),
                StrokeThickness=highlight?3.1:chosen?2.1:1.45, StrokeLineJoin=PenLineJoin.Round };
            foreach(var p in c.xy) path.Points.Add(new Point(X(p[0]),Y(p[1])));
            plot.Children.Add(path);
        }
    }
    [STAThread]
    public static int Main(string[] args) {
        try {
            if(args.Length>0 && args[0]=="--batch") {
                if(args.Length<2) return 2;
                args[1]=Path.GetFullPath(args[1]);
                App=Bundle.Prepare();
                using(var proc=Worker(args.Skip(1).ToArray(),false)) {
                    proc.Start(); proc.WaitForExit(); return proc.ExitCode;
                }
            }
            var app=new Application();
            var ui=new Start();
            if(args.Length>0) ui.Win.Loaded+=async delegate { await ui.LoadFile(args[0]); };
            return app.Run(ui.Win);
        } catch(Exception ex) {
            if(args.Length==0 || args[0]!="--batch") MessageBox.Show(ex.Message,"SuPeR fit kinetics 1:1 V1.0");
            return 1;
        }
    }
}
