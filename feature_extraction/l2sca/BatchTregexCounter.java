import edu.stanford.nlp.trees.Tree;
import edu.stanford.nlp.trees.PennTreeReader;
import edu.stanford.nlp.trees.tregex.TregexPattern;
import edu.stanford.nlp.trees.tregex.TregexMatcher;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.regex.*;

/** Batch counter. Patterns are read from the user's local L2SCA distribution. */
public class BatchTregexCounter {
 static final Pattern WORD = Pattern.compile("\\([A-Z]+\\$? [^\\)\\(-]+\\)");
 static String f(double x) { return String.format(Locale.ROOT, "%.4f", x); }
 static double div(int n,int d) {return n==0||d==0 ? 0 : (double)n/d;}
 public static void main(String[] args) throws Exception {
  if(args.length !=3) {System.err.println("usage: java BatchTregexCounter input_parsed_dir output.csv patterns.txt");System.exit(2);}
  String[] PAT=Files.readAllLines(Paths.get(args[2]),StandardCharsets.UTF_8).toArray(new String[0]);
  if(PAT.length!=13) throw new IllegalArgumentException("Expected 13 patterns");
  TregexPattern[] patt=new TregexPattern[PAT.length];
  for(int i=0;i<patt.length;i++)patt[i]=TregexPattern.compile(PAT[i]);
  List<Path> files=new ArrayList<>();
  try(java.util.stream.Stream<Path> st=Files.list(Paths.get(args[0]))) {st.filter(p->p.getFileName().toString().endsWith(".txt.parsed")).forEach(files::add);}
  files.sort(Comparator.comparing(Path::toString));
  try(BufferedWriter bw=Files.newBufferedWriter(Paths.get(args[1]),StandardCharsets.UTF_8)) {
   bw.write("Filename,W,S,VP,C,T,DC,CT,CP,CN,MLS,MLT,MLC,C/S,VP/T,C/T,DC/C,DC/T,T/S,CT/T,CP/T,CP/C,CN/T,CN/C\n");
   int n=0;
   for(Path p:files) {
    String content=Files.readString(p,StandardCharsets.UTF_8);
    Matcher wm=WORD.matcher(content);int w=0;while(wm.find())w++;
    int[] cnt=new int[patt.length];
    try(PennTreeReader rd=new PennTreeReader(new StringReader(content))) {
     Tree tree; while((tree=rd.readTree())!=null) {
      for(int i=0;i<patt.length;i++) {
       TregexMatcher m=patt[i].matcher(tree);
       // Stanford's -o flag sets non-overlapping matches (distinct matched nodes).
       // Adjust only if mismatch with canonical reference 60 outputs.
       while(m.findNextMatchingNode()) cnt[i]++;
      }
     }
    }
    cnt[7]=cnt[7]+cnt[8]+cnt[9];cnt[2]+=cnt[10];cnt[3]+=cnt[11];cnt[1]+=cnt[12];
    int s=cnt[0], vp=cnt[1], c=cnt[2], t=cnt[3], dc=cnt[4], ct=cnt[5], cp=cnt[6], cn=cnt[7];
    List<String> fields=new ArrayList<>();fields.add(p.getFileName().toString().replace(".parsed",""));fields.add(Integer.toString(w));
    for(int i=0;i<8;i++)fields.add(Integer.toString(cnt[i]));
    double[] ratio={div(w,s),div(w,t),div(w,c),div(c,s),div(vp,t),div(c,t),div(dc,c),div(dc,t),div(t,s),div(ct,t),div(cp,t),div(cp,c),div(cn,t),div(cn,c)};
    for(double v:ratio)fields.add(f(v));
    bw.write(String.join(",",fields));bw.newLine();
    n++;if(n%100==0)System.err.println("Counted "+n+" trees");
   }
   System.err.println("OUTPUT rows="+n);
  }
 }
}
