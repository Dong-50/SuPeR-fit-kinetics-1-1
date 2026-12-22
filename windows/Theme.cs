using System;
using System.IO;
using System.Collections.Generic;
using System.Windows;
using System.Windows.Media;

public sealed partial class Start {
    static bool Light;
    static readonly Dictionary<string,Brush> Paint=new Dictionary<string,Brush>();

    static string ThemePath { get { return Path.Combine(Path.GetDirectoryName(LanguagePath),"theme.txt"); } }
    static bool ReadTheme() {
        try { return File.Exists(ThemePath) && File.ReadAllText(ThemePath).Trim()=="light"; }
        catch(IOException) { return false; }
        catch(UnauthorizedAccessException) { return false; }
    }
    static Brush Ink(string key) { return Paint[key]; }
    static Color ColorOf(string value) { return (Color)ColorConverter.ConvertFromString(value); }
    static void Put(string key,string dark,string light) {
        var brush=new SolidColorBrush(ColorOf(Light?light:dark));
        brush.Freeze();
        Paint[key]=brush;
    }
    static Brush Blend(string a,string b,string c,double stop,Point end) {
        var brush=new LinearGradientBrush {StartPoint=new Point(0,0),EndPoint=end};
        brush.GradientStops.Add(new GradientStop(ColorOf(a),0));
        brush.GradientStops.Add(new GradientStop(ColorOf(b),stop));
        brush.GradientStops.Add(new GradientStop(ColorOf(c),1));
        brush.Freeze();
        return brush;
    }
    static void Palette(Window target) {
        Put("Page","#101216","#F4F5F3");
        Put("Metal","#EDCE92","#80581C");
        Put("MetalFill","#302B23","#FBF6EA");
        Put("MetalEdge","#66543B","#DFCAA4");
        Put("Surface","#191C22","#FFFFFF");
        Put("Text","#F1F0EA","#182F35");
        Put("Heading","#F2E7CF","#132C3B");
        Put("Secondary","#B5B7BC","#54666C");
        Put("Axis","#ADB1BC","#526776");
        Put("Edge","#34373F","#DCE3E0");
        Put("Rule","#343842","#E1E9EF");
        Put("Header","#1D2026","#F2F6F5");
        Put("Footer","#17191D","#FFFFFF");
        Put("Control","#22252B","#F8FAF9");
        Put("Track","#121419","#EAF0EE");
        Put("ButtonEdge","#6D593B","#B3C8C4");
        Put("Accent","#E7CA8D","#00665E");
        Put("Brand","#F5D698","#00665E");
        Put("Inverse","#191712","#FFFFFF");
        Put("Active","#3C3428","#E2F2EF");
        Put("Hover","#383124","#E6F5F3");
        Put("Subtle","#423628","#E4F5F3");
        Put("Outline","#756446","#A6C7C8");
        Put("Disabled","#727477","#8898A1");
        Put("Check","#7A808A","#97ABB6");
        Put("Thumb","#7F715B","#8BA5AD");
        Put("ThumbHover","#B0976D","#567980");
        Put("Error","#FF9F83","#B9362C");
        Put("Good","#62D6B3","#007755");
        Put("Warn","#FFC170","#A95600");
        Put("Bad","#FF8592","#C52F46");
        Put("Neutral","#959CAC","#546675");
        Put("MutedCurve","#535762","#BECBD3");
        Put("MutedFocus","#AEAFB8","#728990");
        Put("FitLine","#FFF3D0","#25383B");
        Put("Trace1","#50CFBD","#00857E");
        Put("Trace2","#78ACFF","#2465C9");
        Put("Trace3","#F2C16F","#BD6A00");
        Put("Trace4","#C497F3","#8043B8");
        Put("Trace5","#FF809C","#C3395C");
        Put("Trace6","#67D1F7","#0085B9");
        Put("Trace7","#BED974","#638216");
        Put("Trace8","#FD9469","#C95422");
        Put("Trace9","#A4ABFF","#6257BF");
        Put("Trace10","#63C68D","#31834E");
        Paint["Champagne"]=Light?Blend("#00877C","#00766F","#006860",0.6,new Point(1,1)):
            Blend("#F6E4BE","#DFC086","#CBA363",0.62,new Point(1,1));
        Paint["Banner"]=Light?Blend("#FFFCF6","#FFFFFF","#FBFDFC",0.36,new Point(1,0.4)):Blend("#25231F","#191A1C","#14161B",0.38,new Point(1,0.6));
        Paint["WelcomeFill"]=Light?Ink("Surface"):new RadialGradientBrush(ColorOf("#2A2722"),ColorOf("#171A20")) {
            Center=new Point(0.5,0.4),RadiusX=0.55,RadiusY=0.7
        };
        foreach(var entry in Paint) target.Resources[entry.Key]=entry.Value;
    }
    void SetTheme(bool light,bool remember) {
        if(busy) return;
        Light=light;
        Palette(Win);
        SetLanguage(English,false);
        if(remember) {
            try {
                Directory.CreateDirectory(Path.GetDirectoryName(ThemePath));
                File.WriteAllText(ThemePath,light?"light":"dark");
            } catch(IOException) { } catch(UnauthorizedAccessException) { }
        }
    }
}
