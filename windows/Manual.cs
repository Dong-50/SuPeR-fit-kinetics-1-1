using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Media;
using System.Windows.Threading;
using Line = System.Windows.Shapes.Line;
using Polyline = System.Windows.Shapes.Polyline;

public sealed partial class Start {
    void OpenManual() {
        if(closing || busy || current==null || doc==null) return;
        try { new ManualSession(this).Show(); }
        catch(Exception ex) { Status(ex.Message,true); }
    }

    public sealed class ManualResult {
        public bool ok {get;set;}
        public string error {get;set;}
        public string modes {get;set;}
        public int[] ids {get;set;}
        public double[][] initial {get;set;}
        public double[][] terminal {get;set;}
        public double?[] KD_by_curve {get;set;}
        public double? KD {get;set;}
        public double? chi {get;set;}
        public double? U {get;set;}
        public int iterations {get;set;}
        public string qc1 {get;set;}
        public string qc2 {get;set;}
        public string qc3 {get;set;}
        public string[] messages {get;set;}
        public double[][][] fit_xy {get;set;}
    }

    sealed class ManualSession {
        static readonly string[] Parameters={"ka","kd","Rmax","tc","RI","Drift"};
        static readonly string[] Defaults={"1e5","1e-3","Ymax","1e8","Ymax/5","0"};
        static readonly string[] Units={"M⁻¹ s⁻¹","s⁻¹","RU","RU M⁻¹ s⁻¹","RU","RU/s"};
        const string DefaultModes="GGGGLC";
        static readonly CultureInfo Inv=CultureInfo.InvariantCulture;
        readonly Start owner;
        readonly Window dialog;
        readonly Channel channel;
        readonly CheckBox[] boxes;
        readonly ComboBox[] modes=new ComboBox[6];
        readonly TextBox[] initial=new TextBox[6];
        readonly Canvas graph;
        readonly CheckBox remove;
        readonly Button fit,copy,select,reset;
        readonly Stopwatch watch=new Stopwatch();
        readonly DispatcherTimer elapsed=new DispatcherTimer {Interval=TimeSpan.FromSeconds(1)};
        readonly DispatcherTimer idle=new DispatcherTimer {Interval=TimeSpan.FromMinutes(2)};
        Process process;
        ManualResult result;
        bool editing, running, leaving, canceled;
        int highlight;

        string T(string zh,string en) { return owner.L(zh,en); }
        TControl At<TControl>(string id) where TControl:FrameworkElement { return (TControl)dialog.FindName(id); }
        void Title(string id,string zh,string en) { At<TextBlock>(id).Text=T(zh,en); }

        public ManualSession(Start main) {
            owner=main;
            channel=main.current;
            using(var stream=typeof(Start).Assembly.GetManifestResourceStream("Manual.xaml"))
                dialog=(Window)System.Windows.Markup.XamlReader.Load(stream);
            foreach(object key in new object[]{"Banner","Card","Primary","Link",typeof(Button),typeof(CheckBox),
                                                typeof(ComboBox),typeof(ComboBoxItem),typeof(ScrollViewer)})
                dialog.Resources[key]=main.Win.FindResource(key);
            Palette(dialog);
            dialog.Owner=main.Win;
            dialog.FontFamily=main.Win.FontFamily;
            dialog.Icon=main.Win.Icon;
            var area=SystemParameters.WorkArea;
            dialog.MinWidth=Math.Min(area.Width,dialog.MinWidth);
            dialog.MinHeight=Math.Min(area.Height,dialog.MinHeight);
            dialog.Width=Math.Min(area.Width,dialog.Width);
            dialog.Height=Math.Min(area.Height,dialog.Height);
            dialog.Title=T("手动拟合","Manual fit")+"  ·  "+main.Win.Title;
            graph=At<Canvas>("ManualGraph");
            remove=At<CheckBox>("ManualTrim");
            remove.IsChecked=main.trim.IsChecked;
            fit=At<Button>("ManualFit");
            copy=At<Button>("ManualCopy");
            select=At<Button>("ManualAll");
            reset=At<Button>("ManualReset");
            boxes=new CheckBox[channel.curves.Length];
            Labels();
            ParametersGrid();
            Curves();
            TableHeader();
            Reset();
            graph.SizeChanged+=delegate { DrawGraph(); };
            fit.Click+=async delegate {
                if(running) { Cancel(); return; }
                await Fit();
            };
            copy.Click+=delegate { Copy(); };
            reset.Click+=delegate { Reset(); };
            remove.Click+=delegate { Changed(); };
            select.Click+=delegate {
                bool value=boxes.Any(b=>b.IsChecked!=true);
                foreach(var box in boxes) box.IsChecked=value;
                Changed();
            };
            elapsed.Tick+=delegate { ShowTime(); };
            dialog.Closing+=(s,e)=>{
                if(running) {
                    leaving=true;
                    e.Cancel=true;
                    Cancel();
                }
            };
        }

        public void Show() {
            idle.Tick+=delegate { if(!running) Release(); };
            try { dialog.ShowDialog(); }
            finally { elapsed.Stop(); Release(); }
        }

        void Release() {
            idle.Stop();
            if(process==null) return;
            if(owner.worker==process) owner.TerminateWorker();
            process.Dispose();
            process=null;
        }

        async Task<string> Calculate(string input) {
            idle.Stop();
            if(process!=null && process.HasExited) Release();
            try {
                if(process==null) {
                    process=Worker(new[]{owner.source,"--manual-session","--lang",owner.Lang},true);
                    process.Start();
                    owner.worker=process;
                    process.BeginErrorReadLine();
                }
                var data=Encoding.UTF8.GetBytes(input+"\n");
                var stream=process.StandardInput.BaseStream;
                await stream.WriteAsync(data,0,data.Length);
                await stream.FlushAsync();
                var line=await process.StandardOutput.ReadLineAsync();
                if(line==null || !line.StartsWith("@manual ",StringComparison.Ordinal))
                    throw new InvalidDataException(T("未收到完整的拟合结果。","Incomplete manual fit response."));
                idle.Start();
                return line.Substring(8);
            } catch {
                Release();
                throw;
            }
        }

        void Labels() {
            Title("ManualTitle","手动拟合","Manual fit");
            At<TextBlock>("ManualChannel").Text="Ch "+channel.number;
            var file=At<TextBlock>("ManualFile");
            file.Text=Path.GetFileName(owner.source);
            file.ToolTip=channel.name+"  ·  "+owner.source;
            Title("ParameterTitle","拟合参数","Fit parameters");
            Title("ParameterLabel","参数","Parameter");
            Title("ModeLabel","拟合方式","Mode");
            Title("InitialLabel","初值 / 固定值","Start / fixed");
            Title("ParameterHint","局部或固定时，可按所选曲线顺序用英文逗号分隔多个值。",
                  "Local or fixed values can be entered as a list, separated by commas in curve order.");
            Title("QualityTitle","质控","Quality control");
            Title("CurveLabel","曲线","Curve");
            Title("CycleLabel","周期","Cycle");
            Title("ResultsTitle","拟合终值","Fitted values");
            Title("ResponseTitle","响应 (RU)","Response (RU)");
            Title("MeasuredLabel","实测","Observed");
            Title("FittedLabel","拟合","Fit");
            Title("EmptyResult","拟合后将显示各曲线的参数终值。","Run a fit to see the parameters for each curve.");
            reset.Content=T("恢复默认","Reset");
            copy.Content=T("复制结果","Copy results");
            copy.ToolTip=T("复制全精度参数、初值和质控，可直接粘贴到表格。","Copy full-precision parameters, starts and QC for a spreadsheet.");
        }

        void ParametersGrid() {
            var panel=At<UniformGrid>("ManualParameters");
            for(int i=0;i<6;i++) {
                var row=new Grid {Margin=new Thickness(0,2,0,2), MaxHeight=39};
                var name=Text(Parameters[i],13,"Heading");
                name.ToolTip=Parameters[i]+"  ·  "+Units[i];
                row.Children.Add(name);
                var mode=modes[i]=new ComboBox {Width=111,Margin=new Thickness(64,0,0,0),
                    HorizontalAlignment=HorizontalAlignment.Left,Foreground=Ink("Brand"),FontSize=12};
                foreach(var item in new[]{T("G  全局","G  Global"),T("L  局部","L  Local"),T("C  固定","C  Fixed")})
                    mode.Items.Add(new ComboBoxItem {Content=item});
                mode.ToolTip=T("全局共享一个值，局部逐条拟合，固定值不参与优化。",
                               "Global shares a value. Local fits each curve separately. Fixed keeps your value.");
                mode.SelectionChanged+=delegate { Changed(); };
                row.Children.Add(mode);
                var input=initial[i]=new TextBox {Margin=new Thickness(182,0,0,0),FontFamily=new FontFamily("Segoe UI"),
                    MaxLength=2048,ToolTip=name.ToolTip+(i==2?"  ·  Ymax":i==4?"  ·  Ymax/5":"")};
                input.TextChanged+=delegate { Changed(); };
                input.GotKeyboardFocus+=delegate { input.SelectAll(); };
                row.Children.Add(input);
                panel.Children.Add(row);
            }
        }

        void Curves() {
            var list=At<StackPanel>("ManualRows");
            for(int i=0;i<boxes.Length;i++) {
                var c=channel.curves[i];
                var detail=new Grid {Width=130, Height=34};
                var swatch=new Border {Background=Key(c), Width=10, Height=4, CornerRadius=new CornerRadius(2),
                    HorizontalAlignment=HorizontalAlignment.Left};
                detail.Children.Add(swatch);
                var label=Text(c.id.ToString(),12,"Text");
                label.Margin=new Thickness(14,0,0,0);
                detail.Children.Add(label);
                var cycle=Text(c.cycle.HasValue?c.cycle.ToString():"—",12,"Secondary");
                cycle.Margin=new Thickness(42,0,0,0);
                detail.Children.Add(cycle);
                var value=Text((1e9*c.concentration).ToString("G5",Inv),12,"Text");
                value.HorizontalAlignment=HorizontalAlignment.Right;
                detail.Children.Add(value);
                var box=boxes[i]=new CheckBox {IsChecked=c.chosen, Content=detail, Margin=new Thickness(10,0,0,0), HorizontalAlignment=HorizontalAlignment.Left,
                    ToolTip=(1e9*c.concentration).ToString("G12",Inv)+" nM  ·  "+c.points+T(" 点"," points")};
                box.Click+=delegate { Changed(); };
                list.Children.Add(Highlight(box,c.id));
            }
        }

        Border Highlight(UIElement child,int id) {
            var tile=new Border {Child=child, Background=Brushes.Transparent, BorderBrush=Ink("Edge"),
                BorderThickness=new Thickness(0,0,0,1)};
            tile.MouseEnter+=delegate { highlight=id; tile.Background=Ink("Hover"); DrawGraph(); };
            tile.MouseLeave+=delegate { highlight=0; tile.Background=Brushes.Transparent; DrawGraph(); };
            return tile;
        }

        void Reset() {
            editing=true;
            for(int i=0;i<6;i++) {
                initial[i].Text=Defaults[i];
                modes[i].SelectedIndex="GLC".IndexOf(DefaultModes[i]);
            }
            editing=false;
            Changed();
        }

        Curve[] Selected() { return channel.curves.Where((c,i)=>boxes[i].IsChecked==true).ToArray(); }

        void Changed() {
            if(editing || running) return;
            result=null;
            highlight=0;
            copy.IsEnabled=false;
            At<StackPanel>("ResultValues").Children.Clear();
            At<TextBlock>("FitSummary").Text="";
            At<TextBlock>("FitSummary").ToolTip=null;
            At<FrameworkElement>("EmptyResult").Visibility=Visibility.Visible;
            At<FrameworkElement>("FitLegend").Visibility=Visibility.Collapsed;
            Quality();
            var curves=Selected();
            At<TextBlock>("CurveCount").Text=T("曲线 ","Curves  ")+curves.Length+" / "+boxes.Length;
            select.Content=curves.Length==boxes.Length?T("清空","Clear"):T("全选","All");
            foreach(var box in boxes) box.Opacity=box.IsChecked==true?1:0.55;
            string problem=null;
            if(curves.Any(c=>c.concentration<=0) || curves.Select(c=>c.concentration).Distinct().Count()<2)
                problem=T("至少选择两个不同的正浓度。","Select at least two distinct positive concentrations.");
            else if(initial.Any(t=>String.IsNullOrWhiteSpace(t.Text)))
                problem=T("请输入所有初值和固定值。","Enter all starting and fixed values.");
            fit.IsEnabled=problem==null;
            fit.Content=T("开始拟合","Run fit");
            Status(problem??T("仅拟合当前通道，曲线选择不影响一键拟合。","This selection applies only to the current manual fit."),problem!=null);
            DrawGraph();
        }

        void Status(string message,bool error=false) {
            var status=At<TextBlock>("ManualStatus");
            status.Text=message;
            status.ToolTip=message;
            status.Foreground=Ink(error?"Error":"Secondary");
        }

        void ShowTime() {
            Status(T("正在拟合","Fitting")+"   ·   "+(int)watch.Elapsed.TotalSeconds+" s"+
                (watch.Elapsed.TotalSeconds<3?"":T("   ·   首次拟合需编译数值内核","   ·   The first fit compiles the numerical routines")));
        }

        void Cancel() {
            canceled=true;
            elapsed.Stop();
            fit.IsEnabled=false;
            Status(T("正在停止…","Stopping…"));
            owner.TerminateWorker();
        }

        void Lock(bool value) {
            running=value;
            copy.IsEnabled=!value && result!=null;
            select.IsEnabled=reset.IsEnabled=remove.IsEnabled=!value;
            foreach(var box in boxes) box.IsEnabled=!value;
            At<UniformGrid>("ManualParameters").IsEnabled=!value;
            fit.IsEnabled=true;
            fit.Content=value?T("停止拟合","Stop fit"):result==null?T("开始拟合","Run fit"):T("重新拟合","Refit");
        }

        async Task Fit() {
            var ids=Selected().Select(c=>c.id).ToArray();
            var request=new {
                token=owner.doc.token, removed=remove.IsChecked==true,
                selected=owner.doc.channels.Select(ch=>ch==channel?ids:new int[0]).ToArray(),
                modes=new string(modes.Select(m=>"GLC"[m.SelectedIndex]).ToArray()),
                initial=initial.Select(t=>t.Text.Trim()).ToArray()
            };
            Changed();
            Lock(true);
            canceled=false;
            watch.Restart();
            elapsed.Start();
            ShowTime();
            try {
                var data=await Calculate(Json.Serialize(request));
                if(canceled) return;
                var answer=await Task.Run(()=>Json.Deserialize<ManualResult>(data));
                if(canceled) return;
                if(!answer.ok) { Status(answer.error,true); return; }
                if(!ids.SequenceEqual(answer.ids) || answer.modes!=request.modes || answer.terminal.Length!=ids.Length
                    || answer.fit_xy.Length!=ids.Length || answer.KD_by_curve.Length!=ids.Length)
                    throw new InvalidDataException(T("拟合结果与输入不一致。","The result does not match the input."));
                result=answer;
                Results();
                Quality();
                DrawGraph();
                Status(T("拟合完成","Fit complete")+"   ·   "+answer.iterations+T(" 次迭代"," iterations")+
                    "   ·   "+watch.Elapsed.TotalSeconds.ToString("0.00",Inv)+" s");
            } catch(Exception ex) {
                result=null;
                if(!canceled) Status(ex.Message,true);
            } finally {
                elapsed.Stop();
                watch.Stop();
                Lock(false);
                if(canceled) { Release(); Status(T("拟合已停止。","Fit stopped.")); }
                if(leaving && !owner.closing) dialog.Close();
            }
        }

        static string Value(double? x,string format="G5") {
            return x.HasValue?x.Value.ToString(format,Inv):"—";
        }

        static void Cells(Grid row,string[] values,string[] hints,bool heading) {
            for(int i=0;i<values.Length;i++) {
                var cell=Text(values[i],heading?11.5:12,heading?"Secondary":i==7?"Brand":"Text");
                cell.FontFamily=new FontFamily("Segoe UI, Microsoft YaHei UI");
                cell.HorizontalAlignment=HorizontalAlignment.Stretch;
                cell.TextAlignment=TextAlignment.Center;
                cell.TextTrimming=TextTrimming.CharacterEllipsis;
                cell.ToolTip=hints[i];
                if(i==7) cell.FontWeight=FontWeights.SemiBold;
                Grid.SetColumn(cell,i);
                row.ColumnDefinitions.Add(new ColumnDefinition {Width=new GridLength(i==0?0.74:i==7?1.2:1,GridUnitType.Star)});
                row.Children.Add(cell);
            }
        }

        void TableHeader() {
            string label=T("曲线","Curve");
            var names=new[]{label}.Concat(Parameters).Concat(new[]{"KD (M)"}).ToArray();
            var tips=new[]{label}.Concat(Parameters.Select((p,i)=>p+"  ·  "+Units[i])).Concat(new[]{"KD (M)"}).ToArray();
            Cells(At<Grid>("ResultHeader"),names,tips,true);
        }

        void Results() {
            var summary=At<TextBlock>("FitSummary");
            string kd=result.KD.HasValue?Value(result.KD,"0.00e+00")+" M":result.modes.Substring(0,2).Contains("L")?T("逐曲线","per curve"):"—";
            summary.Text="KD  "+kd+"     ·     χ²  "+Value(result.chi)+" RU²     ·     U  "+Value(result.U);
            summary.ToolTip=summary.Text;
            At<FrameworkElement>("EmptyResult").Visibility=Visibility.Collapsed;
            At<FrameworkElement>("FitLegend").Visibility=Visibility.Visible;
            var list=At<StackPanel>("ResultValues");
            list.Children.Clear();
            for(int i=0;i<result.ids.Length;i++) {
                int id=result.ids[i];
                var row=new Grid {Height=24};
                var values=new string[8];
                var hints=new string[8];
                values[0]=hints[0]=id.ToString();
                for(int j=0;j<6;j++) {
                    values[j+1]=Value(result.terminal[i][j],"G4");
                    hints[j+1]=Parameters[j]+" ["+result.modes[j]+"]  "+Value(result.initial[i][j],"R")+
                        "  →  "+Value(result.terminal[i][j],"R")+"  "+Units[j];
                }
                values[7]=Value(result.KD_by_curve[i],"0.00e+00");
                hints[7]="KD  "+Value(result.KD_by_curve[i],"R")+" M";
                Cells(row,values,hints,false);
                ((TextBlock)row.Children[0]).Foreground=Key(channel.curves.First(c=>c.id==id));
                list.Children.Add(Highlight(row,id));
            }
            At<ScrollViewer>("ResultScroll").ScrollToHome();
        }

        void Quality() {
            var list=At<StackPanel>("QualityRows");
            list.Children.Clear();
            string[] labels={T("速率常数","Rate constants"),T("唯一性 · U","Uniqueness · U"),T("折射率 · RI","Refractive index · RI")};
            var colors=result==null?new string[3]:new[]{result.qc1,result.qc2,result.qc3};
            for(int i=0;i<3;i++) {
                string color=colors[i], hex=color=="green"?"Good":color=="orange"?"Warn":color=="red"?"Bad":"Neutral";
                string label=color=="green"?T("通过","Pass"):color=="orange"?T("警告","Warning"):
                    color=="red"?T("未通过","Fail"):color=="grey"?T("未评估","Not evaluated"):result==null?T("待拟合","Pending"):T("未知","Unknown");
                var block=new StackPanel {Margin=new Thickness(0,6,7,7)};
                var line=new DockPanel();
                var dot=new Border {Width=8,Height=8,Background=Ink(hex),CornerRadius=new CornerRadius(4),Margin=new Thickness(0,0,8,0)};
                line.Children.Add(dot);
                var title=Text(labels[i],12.5,"Heading");
                title.FontWeight=FontWeights.SemiBold;
                line.Children.Add(title);
                var state=Text(label,12,hex);
                state.HorizontalAlignment=HorizontalAlignment.Right;
                line.Children.Add(state);
                block.Children.Add(line);
                if(result!=null) {
                    var note=Text(result.messages[i],12,"Secondary");
                    note.FontFamily=new FontFamily("Segoe UI, Microsoft YaHei UI");
                    note.Margin=new Thickness(16,2,0,0);
                    note.TextWrapping=TextWrapping.Wrap;
                    block.Children.Add(note);
                }
                list.Children.Add(block);
            }
            At<ScrollViewer>("QualityScroll").ScrollToHome();
        }

        void Copy() {
            if(result==null || running) return;
            var outText=new StringBuilder();
            outText.AppendLine("Channel\tModes\tRemove ranges\tChi² (RU²)\tU\tIterations");
            outText.AppendLine(String.Join("\t",channel.number.ToString(),result.modes,remove.IsChecked==true?"Yes":"No",
                Value(result.chi,"R"),Value(result.U,"R"),result.iterations.ToString()));
            outText.AppendLine("Curve\tCycle\tConcentration (nM)\tKD (M)\t"+String.Join("\t",Parameters)+
                "\t"+String.Join("\t",Parameters.Select(p=>p+" (initial)")));
            for(int i=0;i<result.ids.Length;i++) {
                var c=channel.curves.First(x=>x.id==result.ids[i]);
                outText.AppendLine(String.Join("\t",c.id.ToString(),c.cycle.ToString(),Value(c.concentration*1e9,"R"),
                    Value(result.KD_by_curve[i],"R"),String.Join("\t",result.terminal[i].Select(x=>Value(x,"R"))),
                    String.Join("\t",result.initial[i].Select(x=>Value(x,"R")))));
            }
            var checks=new[]{result.qc1,result.qc2,result.qc3};
            var names=new[]{"Rate constants","U","RI"};
            for(int i=0;i<3;i++) outText.AppendLine(names[i]+"\t"+checks[i]+"\t"+result.messages[i]);
            try {
                Clipboard.SetText(outText.ToString());
                Status(T("已复制参数与质控，可粘贴到表格。","Parameters and QC copied. Paste into a spreadsheet."));
            } catch(System.Runtime.InteropServices.COMException) {
                Status(T("剪贴板忙，请重试。","Clipboard busy. Try again."),true);
            }
        }

        void Mark(string text,double x,double y,double anchor) {
            var label=Text(text,11.5,"Axis");
            label.Measure(new Size(double.PositiveInfinity,double.PositiveInfinity));
            Canvas.SetLeft(label,Math.Min(graph.ActualWidth-label.DesiredSize.Width,Math.Max(0,x-anchor*label.DesiredSize.Width)));
            Canvas.SetTop(label,y);
            graph.Children.Add(label);
        }

        void Guide(double x,double y,double x1,double y1) {
            graph.Children.Add(new Line {X1=x, Y1=y, X2=x1, Y2=y1, Stroke=Ink("Rule"), StrokeThickness=1});
        }

        void DrawGraph() {
            graph.Children.Clear();
            double left=46,right=graph.ActualWidth-12,top=10,bottom=graph.ActualHeight-45;
            if(right-left<80 || bottom-top<45) return;
            var selected=new HashSet<int>(Selected().Select(c=>c.id));
            var points=channel.curves.SelectMany(c=>c.xy);
            if(result!=null) points=points.Concat(result.fit_xy.SelectMany(row=>row));
            double x0=double.PositiveInfinity,x1=double.NegativeInfinity,y0=0,y1=0;
            foreach(var point in points) {
                x0=Math.Min(x0,point[0]); x1=Math.Max(x1,point[0]);
                y0=Math.Min(y0,point[1]); y1=Math.Max(y1,point[1]);
            }
            if(x1<=x0) x1=x0+1;
            if(y1<=y0) y1=y0+1;
            double margin=(y1-y0)*0.045;
            double dx=Interval(x1-x0,right<430?4:6),dy=Interval(y1-y0,5);
            y0-=margin; y1+=margin;
            Func<double,double> X=v=>left+(right-left)*(v-x0)/(x1-x0);
            Func<double,double> Y=v=>bottom-(bottom-top)*(v-y0)/(y1-y0);
            for(int i=0;i<=10;i++) {
                double val=(Math.Ceiling(y0/dy)+i)*dy;
                if(val>y1+dy*0.001) break;
                Guide(left,Y(val),right,Y(val)); Mark(Tick(val,dy),left-8,Y(val)-8,1);
            }
            Guide(left,top,left,bottom); Guide(left,bottom,right,bottom);
            for(int i=0;i<=10;i++) {
                double val=(Math.Ceiling(x0/dx)+i)*dx;
                if(val>x1+dx*0.001) break;
                Guide(X(val),bottom,X(val),bottom+4); Mark(Tick(val,dx),X(val),bottom+6,0.5);
            }
            Mark(T("时间 (s)","Time (s)"),(left+right)/2,bottom+25,0.5);
            foreach(var curve in channel.curves.OrderBy(c=>c.id==highlight?2:selected.Contains(c.id)?1:0)) {
                bool focus=highlight==curve.id, chosen=selected.Contains(curve.id);
                double opacity=highlight==0 || focus?1:0.32;
                var line=new Polyline {Stroke=chosen?Key(curve):Ink(focus?"MutedFocus":"MutedCurve"),
                    StrokeThickness=focus?3.1:chosen?2:1.35, StrokeLineJoin=PenLineJoin.Round,Opacity=opacity};
                foreach(var p in curve.xy) line.Points.Add(new Point(X(p[0]),Y(p[1])));
                graph.Children.Add(line);
                if(result==null || !chosen) continue;
                var overlay=new Polyline {Stroke=Ink("FitLine"), StrokeThickness=focus?2.1:1.45,
                    StrokeDashArray=new DoubleCollection {3,2}, StrokeLineJoin=PenLineJoin.Round, Opacity=opacity};
                foreach(var p in result.fit_xy[Array.IndexOf(result.ids,curve.id)])
                    overlay.Points.Add(new Point(X(p[0]),Y(p[1])));
                graph.Children.Add(overlay);
            }
        }
    }
}
