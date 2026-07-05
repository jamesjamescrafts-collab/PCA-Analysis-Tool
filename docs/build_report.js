const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  AlignmentType, HeadingLevel, BorderStyle, WidthType, ShadingType,
  PageNumber, Header, Footer, ImageRun, LevelFormat
} = require("/tmp/node_modules/docx");

const NAVY = "1F3864", BLUE = "2E75B6", LIGHT = "D9E2F3", GREEN = "548235",
      RED = "C00000", GREY = "808080", HDR = "BDD7EE";

const border = { style: BorderStyle.SINGLE, size: 1, color: "CCCCCC" };
const borders = { top: border, bottom: border, left: border, right: border };
const CW = 9360;

function H1(t){return new Paragraph({heading:HeadingLevel.HEADING_1,children:[new TextRun(t)]});}
function H2(t){return new Paragraph({heading:HeadingLevel.HEADING_2,children:[new TextRun(t)]});}
function P(runs,opts={}){return new Paragraph({spacing:{after:120},...opts,
  children:(Array.isArray(runs)?runs:[new TextRun(runs)])});}
function cell(text,{w,fill,bold,color,align}={}){
  return new TableCell({borders,width:{size:w,type:WidthType.DXA},
    shading:fill?{fill,type:ShadingType.CLEAR}:undefined,
    margins:{top:60,bottom:60,left:120,right:120},
    children:[new Paragraph({alignment:align||AlignmentType.LEFT,
      children:[new TextRun({text:text,bold:!!bold,color:color||"000000",size:19})]})]});
}
function headerRow(cells,widths){
  return new TableRow({tableHeader:true,children:cells.map((c,i)=>cell(c,{w:widths[i],fill:HDR,bold:true}))});
}
function row(cells,widths,opts=[]){
  return new TableRow({children:cells.map((c,i)=>cell(c,{w:widths[i],...(opts[i]||{})}))});
}
const STATUS = ok => ({color: ok?GREEN:RED, bold:true, align:AlignmentType.CENTER});

const children = [];

// ---- Title ----
children.push(new Paragraph({spacing:{after:40},children:[
  new TextRun({text:"PCA Analysis Tool — External Stress-Test Report",bold:true,size:36,color:NAVY})]}));
children.push(new Paragraph({spacing:{after:200},
  border:{bottom:{style:BorderStyle.SINGLE,size:6,color:BLUE,space:1}},
  children:[new TextRun({text:"Validation against scikit-learn on authoritative UCI / Kaggle datasets",
    italics:true,size:22,color:GREY})]}));
children.push(P([new TextRun({text:"Date: ",bold:true}),new TextRun("22 June 2026"),
  new TextRun({text:"      Scope: ",bold:true}),new TextRun("pca_core.py, plots.py, cli.py"),
  new TextRun({text:"      Harness: ",bold:true}),new TextRun("stress_test.py (32 checks)")]));

// ---- Summary ----
children.push(H1("Summary"));
children.push(P("The PCA pipeline is numerically sound. On four authoritative datasets its explained variance, component scores, and loadings reproduce scikit-learn's PCA to floating-point precision (largest discrepancy ~1e-14). It also handles most messy-data conditions gracefully — scattered missing values, extreme scale differences, constant columns, and European semicolon-separated exports all behave correctly."));
children.push(P([
  new TextRun("One real defect was found: a column that is "),
  new TextRun({text:"entirely empty",bold:true}),
  new TextRun(" (all-NaN) poisons the whole run and crashes with a misleading error. This is not a contrived case — the most-downloaded Kaggle copy of the Breast Cancer Wisconsin dataset ships with exactly such a trailing column ("),
  new TextRun({text:"Unnamed: 32",italics:true}),
  new TextRun("). With default settings the tool fails on that file out of the box.")]));
children.push(P([new TextRun({text:"Result: ",bold:true}),
  new TextRun({text:"31 of 32 checks passed. ",bold:true,color:GREEN}),
  new TextRun("1 failure (one bug, ranked High). Recommended fix is a two-line change.")]));

// ---- Methodology ----
children.push(H1("Datasets & Method"));
children.push(P([new TextRun("Per your guidance, only trustworthy sources were used. The four reference datasets are the canonical UCI Machine Learning Repository sets that Kaggle itself hosts, taken from their version-pinned, vetted copies bundled in scikit-learn 1.7.2 — reproducible and identical to the Kaggle pages. The Palmer Penguins file already in your folder (which contains genuine missing values) was used for real-world NaN handling.")]));
const dw=[2600,1500,1600,3660];
children.push(new Table({width:{size:CW,type:WidthType.DXA},columnWidths:dw,rows:[
  headerRow(["Dataset","Shape","Source","Why included"],dw),
  row(["Breast Cancer Wisconsin","569 × 30","UCI / Kaggle","High-dimensional; basis for edge cases"],dw),
  row(["Wine","178 × 13","UCI / Kaggle","Multi-class; medium dimensionality"],dw),
  row(["Diabetes","442 × 10","UCI / Kaggle","Pre-scaled regression features"],dw),
  row(["Iris","150 × 4","UCI / Kaggle","Small, classic baseline"],dw),
  row(["Palmer Penguins","344 × 4","Tool folder","Real missing values"],dw),
]}));
children.push(P(" ",{spacing:{after:40}}));
children.push(P([new TextRun({text:"Correctness method: ",bold:true}),
  new TextRun("for each dataset the same features were standardized (z-score, ddof=1) and run through both the tool and scikit-learn's full-SVD PCA. Explained-variance ratio, absolute explained variance, scores, and loadings were compared (scores/loadings aligned for the arbitrary per-component sign). Robustness cases were derived by corrupting the real data in controlled ways.")]));

// ---- Correctness ----
children.push(H1("Correctness vs scikit-learn"));
children.push(P("All four datasets matched on every metric. Maximum absolute differences:"));
const cw2=[2900,1900,2280,2280];
children.push(new Table({width:{size:CW,type:WidthType.DXA},columnWidths:cw2,rows:[
  headerRow(["Dataset","EVR Δ","Scores Δ","Loadings Δ"],cw2),
  row(["Breast Cancer (569×30)","3.6e-16","3.4e-14","3.4e-15"],cw2),
  row(["Wine (178×13)","1.7e-16","4.6e-14","7.1e-15"],cw2),
  row(["Diabetes (442×10)","2.8e-16","1.8e-14","4.1e-15"],cw2),
  row(["Iris (150×4)","1.1e-16","4.7e-15","4.4e-16"],cw2),
]}));
children.push(P(" ",{spacing:{after:40}}));
children.push(P([new TextRun("Explained-variance ratios also summed to exactly 1.0 when all components were kept. "),
  new TextRun({text:"The SVD implementation is correct.",bold:true})]));

// ---- Robustness ----
children.push(H1("Robustness & Edge Cases"));
const rw=[5400,1300,2660];
children.push(new Table({width:{size:CW,type:WidthType.DXA},columnWidths:rw,rows:[
  headerRow(["Check","Result","Notes"],rw),
  row(["All-NaN column present (Kaggle 'Unnamed: 32')","FAIL","Crashes; see Findings"],rw,[{},STATUS(false),{}]),
  row(["Constant / zero-variance column","PASS","Scores stay finite"],rw,[{},STATUS(true),{}]),
  row(["Scattered NaNs across cells","PASS","Rows dropped, labels stay aligned"],rw,[{},STATUS(true),{}]),
  row(["Extreme scale difference (×1e9)","PASS","Standardization neutralizes it"],rw,[{},STATUS(true),{}]),
  row(["Only one numeric column","PASS","Clear, informative error"],rw,[{},STATUS(true),{}]),
  row(["Semicolon-separated CSV","PASS","Delimiter fallback works"],rw,[{},STATUS(true),{}]),
  row(["Palmer Penguins (real NaNs)","PASS","Runs end-to-end (342 rows)"],rw,[{},STATUS(true),{}]),
  row(["Duplicate column names","PASS","No crash"],rw,[{},STATUS(true),{}]),
  row(["top_k larger than column count","PASS","Clamps gracefully"],rw,[{},STATUS(true),{}]),
  row(["Plots render to non-empty PNGs","PASS","Scree + 2D + 3D"],rw,[{},STATUS(true),{}]),
  row(["HDF5 save/load round-trip","PASS","Arrays + labels preserved"],rw,[{},STATUS(true),{}]),
]}));

// ---- Findings ----
children.push(H1("Findings"));
children.push(new Paragraph({spacing:{after:80},shading:{fill:"FCE4E4",type:ShadingType.CLEAR},
  border:{left:{style:BorderStyle.SINGLE,size:18,color:RED,space:6}},
  children:[new TextRun({text:"FINDING 1 — Severity: HIGH",bold:true,color:RED,size:22})]}));
children.push(P([new TextRun({text:"An all-NaN feature column causes a total run failure with a misleading message.",bold:true})]));
children.push(P([new TextRun({text:"Trigger: ",bold:true}),
  new TextRun("Default invocation (no top_k / threshold) on any CSV containing a column that is empty for every row. The canonical Kaggle Breast Cancer Wisconsin CSV ('"),
  new TextRun({text:"data.csv",italics:true}),
  new TextRun("') has a trailing all-empty '"),
  new TextRun({text:"Unnamed: 32",italics:true}),
  new TextRun("' column, so the tool fails on that popular file as-is.")]));
children.push(P([new TextRun({text:"Root cause: ",bold:true}),
  new TextRun("an all-NaN column has variance = NaN. With default selection (keep all numeric columns) it is included as a feature. "),
  new TextRun({text:"run_pca",italics:true}),
  new TextRun(" then drops every row containing any NaN in the selected features — since this column is NaN in all rows, all rows are dropped, leaving < 2 rows and raising "),
  new TextRun({text:"“Fewer than 2 complete rows after cleaning.”",italics:true})]));
children.push(P([new TextRun({text:"Why it's misleading: ",bold:true}),
  new TextRun("the message blames the data's row completeness, when in fact a single junk column is responsible. A user with a perfectly good 569-row dataset is told they have fewer than 2 usable rows.")]));
children.push(P([new TextRun({text:"Confirmed: ",bold:true}),
  new TextRun("fails with and without a label column; "),
  new TextRun({text:"top_k",italics:true}),
  new TextRun(" avoids it (the NaN-variance column sorts last and is excluded), which is why partial usage can mask the bug.")]));
children.push(P([new TextRun({text:"Recommended fix: ",bold:true}),
  new TextRun("drop columns whose variance is NaN (all-empty) during selection. In "),
  new TextRun({text:"rank_by_variance",italics:true}),
  new TextRun(" / "),
  new TextRun({text:"select_high_variability",italics:true}),
  new TextRun(", filter out non-finite variance measures before ranking, e.g. "),
  new TextRun({text:"ranking = ranking[np.isfinite(ranking)]",italics:true,font:"Consolas"}),
  new TextRun(". A column with no data carries no information and should simply be ignored, the same way a constant column already is.")]));

children.push(new Paragraph({spacing:{before:160,after:80},shading:{fill:"FFF2CC",type:ShadingType.CLEAR},
  border:{left:{style:BorderStyle.SINGLE,size:18,color:"BF9000",space:6}},
  children:[new TextRun({text:"OBSERVATION — Severity: LOW",bold:true,color:"7F6000",size:22})]}));
children.push(P([new TextRun({text:"Constant columns are kept and add a spurious zero-variance component. ",bold:true}),
  new TextRun("A zero-variance column is standardized to all zeros and contributes a meaningless extra principal component (0% variance) to the scree plot. It does not corrupt results, but dropping zero-variance columns alongside the all-NaN fix would make the output cleaner and the component count more honest.")]));

// ---- Output quality + figure ----
children.push(H1("Output Quality"));
children.push(P("Scree, 2D, and 3D score plots all rendered correctly, and the HDF5 cache round-tripped scores, variance, feature ranking, and sample labels without loss. Example scree plot from the Breast Cancer run (top-10 features):"));
const img = "stress_tmp/plots/pca_scree.png";
if (fs.existsSync(img)) {
  children.push(new Paragraph({alignment:AlignmentType.CENTER,spacing:{before:80,after:80},
    children:[new ImageRun({type:"png",data:fs.readFileSync(img),
      transformation:{width:460,height:297},
      altText:{title:"Scree plot",description:"Explained variance per component",name:"scree"}})]}));
}

// ---- Recommendations ----
children.push(H1("Recommendations"));
[
 "Fix Finding 1: ignore columns with non-finite (NaN) variance during feature selection, so all-empty columns like Kaggle's 'Unnamed: 32' are skipped rather than crashing the run.",
 "Improve the error message: when a selected column is all-NaN, name the offending column instead of reporting a row-count failure.",
 "Optionally drop zero-variance columns too, to avoid spurious 0% components.",
 "Keep stress_test.py in the repo as a regression guard — it reproduces the bug and verifies the sklearn-parity guarantees on every change."
].forEach(t=>children.push(new Paragraph({numbering:{reference:"recs",level:0},spacing:{after:80},
  children:[new TextRun(t)]})));

children.push(new Paragraph({spacing:{before:160},border:{top:{style:BorderStyle.SINGLE,size:4,color:"CCCCCC",space:4}},
  children:[new TextRun({text:"Artifacts: external_data/ (datasets), stress_test.py (harness), stress_tmp/ (generated edge-case files & plots).",
    italics:true,size:18,color:GREY})]}));

const doc = new Document({
  styles:{default:{document:{run:{font:"Arial",size:22}}},
    paragraphStyles:[
      {id:"Heading1",name:"Heading 1",basedOn:"Normal",next:"Normal",quickFormat:true,
        run:{size:28,bold:true,color:NAVY,font:"Arial"},
        paragraph:{spacing:{before:280,after:140},outlineLevel:0}},
      {id:"Heading2",name:"Heading 2",basedOn:"Normal",next:"Normal",quickFormat:true,
        run:{size:24,bold:true,color:BLUE,font:"Arial"},
        paragraph:{spacing:{before:180,after:100},outlineLevel:1}},
    ]},
  numbering:{config:[{reference:"recs",levels:[{level:0,format:LevelFormat.DECIMAL,text:"%1.",
    alignment:AlignmentType.LEFT,style:{paragraph:{indent:{left:540,hanging:300}}}}]}]},
  sections:[{
    properties:{page:{size:{width:12240,height:15840},margin:{top:1440,right:1440,bottom:1440,left:1440}}},
    footers:{default:new Footer({children:[new Paragraph({alignment:AlignmentType.CENTER,
      children:[new TextRun({text:"PCA Tool Stress-Test Report  ·  Page ",size:16,color:GREY}),
        new TextRun({children:[PageNumber.CURRENT],size:16,color:GREY})]})]})},
    children
  }]
});
Packer.toBuffer(doc).then(b=>{fs.writeFileSync("PCA_Stress_Test_Report.docx",b);console.log("written",b.length);});
