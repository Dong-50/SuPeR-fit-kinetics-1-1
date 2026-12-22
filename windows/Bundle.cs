using System;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Security.Cryptography;
using System.Threading;

internal static class Bundle {
    static FileStream Lock(string path) {
        for(int i=0;;i++) {
            try { return File.Open(path,FileMode.OpenOrCreate,FileAccess.ReadWrite,FileShare.None); }
            catch(IOException) { if(i>=450) throw; Thread.Sleep(100); }
        }
    }
    static string Hash(Stream stream) {
        using(var sha=SHA256.Create()) return Convert.ToBase64String(sha.ComputeHash(stream));
    }
    static string Local(string folder,string relative) {
        string path=Path.GetFullPath(Path.Combine(folder,relative.Replace('/','\\')));
        if(!path.StartsWith(folder+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("文件路径无效。");
        return path;
    }
    static bool Plain(string path) {
        return (File.GetAttributes(path)&FileAttributes.ReparsePoint)==0;
    }
    static int CountFiles(string path) {
        if(!Plain(path)) return -1;
        int n=Directory.GetFiles(path).Length;
        foreach(string sub in Directory.GetDirectories(path)) {
            int k=CountFiles(sub);
            if(k<0) return -1;
            n+=k;
        }
        return n;
    }
    static bool Valid(ZipArchive zip,string folder) {
        try {
            if(!Plain(folder) || CountFiles(Local(folder,"app"))!=zip.Entries.Count) return false;
            for(int i=0;i<zip.Entries.Count;i++) {
                var entry=zip.Entries[i];
                var path=Local(folder,entry.FullName);
                if(!Plain(path)) return false;
                using(var file=File.OpenRead(path))
                    if(file.Length!=entry.Length || Hash(file)!=Contents.Files[i]) return false;
            }
            return true;
        } catch(IOException) { return false; }
          catch(UnauthorizedAccessException) { return false; }
    }
    public static string Prepare() {
        var local=Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if(string.IsNullOrWhiteSpace(local) || !Path.IsPathRooted(local))
            throw new IOException("找不到当前 Windows 用户的本地应用目录。");
        var root=Path.Combine(local,"SuPeRFit");
        Directory.CreateDirectory(root);
        using(var gate=Lock(Local(root,"prepare.lock")))
        using(var stream=typeof(Bundle).Assembly.GetManifestResourceStream("runtime.zip"))
        using(var zip=new ZipArchive(stream,ZipArchiveMode.Read)) {
            if(zip.Entries.Count!=Contents.Files.Length || zip.Entries.Any(e=>!e.FullName.StartsWith("app/",StringComparison.Ordinal)))
                throw new InvalidDataException("内置运行环境损坏，请重新复制 EXE。");
            for(int i=0;i<100;i++) {
                var dir=Local(root,Contents.Id+(i==0?"":"-"+i));
                if(Directory.Exists(dir)) {
                    if(Valid(zip,dir)) return Local(dir,"app");
                    continue;
                }
                Directory.CreateDirectory(dir);
                foreach(var entry in zip.Entries) {
                    var path=Local(dir,entry.FullName);
                    Directory.CreateDirectory(Path.GetDirectoryName(path));
                    using(var input=entry.Open())
                    using(var output=File.Open(path,FileMode.CreateNew,FileAccess.Write,FileShare.None))
                        input.CopyTo(output);
                }
                if(!Valid(zip,dir)) throw new InvalidDataException("运行文件校验失败，请检查磁盘空间和本机应用限制。");
                return Local(dir,"app");
            }
        }
        throw new IOException("无法使用本地缓存，请检查当前用户的本地应用目录。");
    }
}
