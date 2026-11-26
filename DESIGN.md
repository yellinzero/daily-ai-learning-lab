---
name: 每天学一点 AI 知识配套实验
description: 用可操作的字词、数字和演算解释 AI 机制。
colors:
  ink: "#17243a"
  muted: "#526176"
  line: "#dce3ec"
  canvas: "#f6f8fb"
  paper: "#fff"
  content: "#2351ad"
  content-soft: "#eef3ff"
  position: "#116b59"
  position-soft: "#edf7f2"
  result: "#6941a5"
  result-soft: "#f4f0fb"
  content-hover: "#1b408b"
  quiet-hover: "#eaf0f8"
  tab-hover: "#edf1f7"
  step-idle: "#e4eaf2"
  word-idle: "#68778c"
  weight-track: "#e7ecf3"
  weight-idle: "#9ba9bd"
  converter: "#e9eef5"
  coordinate-circle: "#9aabba"
  coordinate-axis: "#c3cdda"
typography:
  display:
    fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif'
    fontSize: "clamp(2.2rem,5vw,3.3rem)"
    fontWeight: 700
    lineHeight: 1.3
    letterSpacing: "-.025em"
  headline:
    fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif'
    fontSize: "clamp(1.8rem,3.2vw,2.6rem)"
    fontWeight: 700
    lineHeight: 1.35
    letterSpacing: "-.025em"
  title:
    fontSize: "1.23rem"
    fontWeight: 650
    lineHeight: 1.5
  body:
    fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif'
    fontSize: "16px"
    lineHeight: 1.65
  label:
    fontSize: "13px"
    lineHeight: 1.65
  number:
    fontFamily: "ui-monospace, SFMono-Regular, Consolas, monospace"
    fontSize: "22px"
    fontWeight: 600
rounded:
  control: "8px"
  surface: "12px"
  coordinate-result: "10px"
  step-index: "50%"
spacing:
  inline: "8px"
  compact: "10px"
  control: "15px"
  mobile-gutter: "16px"
  tablet-gutter: "20px"
  section: "22px"
  desktop-gutter: "32px"
components:
  button-primary:
    backgroundColor: "{colors.content}"
    textColor: "{colors.paper}"
    rounded: "{rounded.control}"
    padding: "10px 15px"
    typography: "{typography.label}"
  button-primary-hover:
    backgroundColor: "{colors.content-hover}"
  button-quiet:
    textColor: "{colors.muted}"
    backgroundColor: "transparent"
    rounded: "{rounded.control}"
    padding: "10px 15px"
    typography: "{typography.label}"
  button-quiet-hover:
    backgroundColor: "{colors.quiet-hover}"
  step-tab-selected:
    backgroundColor: "transparent"
    textColor: "{colors.content}"
    padding: "13px 14px"
  attention-fill-observed:
    backgroundColor: "{colors.content}"
    rounded: "{rounded.control}"
    height: "100%"
  generator-position-selected:
    backgroundColor: "{colors.position-soft}"
    textColor: "{colors.position}"
    rounded: "{rounded.control}"
    padding: "8px 10px"
  query-selected:
    backgroundColor: "{colors.content-soft}"
    textColor: "{colors.content}"
    rounded: "{rounded.control}"
    padding: "8px 13px"
  coordinate-result:
    backgroundColor: "{colors.position-soft}"
    textColor: "{colors.position}"
    rounded: "{rounded.coordinate-result}"
    padding: "15px 16px"
  publication-links:
    textColor: "{colors.muted}"
  dimension-selected:
    backgroundColor: "{colors.content-soft}"
    textColor: "{colors.content}"
    rounded: "{rounded.control}"
    padding: "7px 12px"
  word-token:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.word-idle}"
    rounded: "{rounded.surface}"
  word-token-observed:
    backgroundColor: "{colors.content-soft}"
    textColor: "{colors.content}"
    rounded: "{rounded.surface}"
  equation-content:
    backgroundColor: "{colors.content-soft}"
    textColor: "{colors.content}"
    rounded: "{rounded.surface}"
    padding: "20px 8px"
  equation-position:
    backgroundColor: "{colors.position-soft}"
    textColor: "{colors.position}"
    rounded: "{rounded.surface}"
    padding: "20px 8px"
  equation-result:
    backgroundColor: "{colors.result-soft}"
    textColor: "{colors.result}"
    rounded: "{rounded.surface}"
    padding: "20px 8px"
---

# Design System: 每天学一点 AI 知识配套实验

## Overview

**Creative North Star: "可操作的演算页"**

浅灰蓝底色承托开放的阅读区域，以深色中文正文、清楚的分隔线和少量浅色数据面组织内容。FuniqLab 与“每天学一点 AI 知识”组成持续可见的系列标识；标题直接提出可观察的问题，操作使用直白的中文动词。

视觉重点落在字词、位置和计算数字。留白区分教学段落，颜色区分数据含义，动画帮助追踪同一个对象。位置生成规则与关注演算直接列出关键数值，二维与四维共用阅读顺序，可展开内容补充规则解释、周期性边界和逐项汇总。

**Key Characteristics:**

- 中文阅读优先，标题、说明、操作与数字有明确层级。
- 蓝、绿、紫分别标记字、位置和相加结果。
- 开放分栏与浅色数据面形成结构，不使用投影。
- 操作与主要变化相邻，手机保留简短而完整的数据标签。

## Colors

主色与两种数据色都使用深色文字搭配同色浅底，背景与辅助文字保持安静。

### Primary

- **字词蓝（content / content-soft）**：标记被观察的“猫”、字本身的数字、该字的关注条；也用于主要按钮、当前步骤、搬字位置选择、维度模式、查询条件和焦点轮廓。
- **深蓝悬停（content-hover）**：主要按钮的悬停状态。

### Secondary

- **位置绿（position / position-soft）**：位置编号、单位圆的半径与投影、位置编码数字、所选生成位置和固定编码表选中行；正确作答反馈也使用此绿色。

### Tertiary

- **结果紫（result / result-soft）**：两组数字相加后的结果，使进入后续计算的数据有独立身份。

### Neutral

- **正文深墨（ink）与辅助灰蓝（muted）**：分别承载标题、正文和解释、标注、次要导航。
- **阅读底（canvas）、白色数据面（paper）与分隔线（line）**：构成页面、字词格和章节边界。
- **安静状态色（quiet-hover / tab-hover / step-idle / word-idle）**：承载次要按钮悬停、步骤悬停、未选步骤编号和其他字词。
- **关注条中性色（weight-track / weight-idle）**：分别用于关注条底轨和非观察字的填充。
- **浅灰蓝辅助面（converter）**：换算内容的中性色背景。
- **圆周灰（coordinate-circle）与坐标轴灰（coordinate-axis）**：区分单位圆边界与横纵坐标轴，让绿色投影和编码结果更突出。

**The 数据身份 Rule.** 同一数据含义在字词、数字和图解中保持同一种颜色；同时保留文字标签，不能只靠颜色说明含义。

## Typography

**Display Font / Body Font:** 系统字体栈，依次使用 Apple 系统字体、Segoe UI、苹方、微软雅黑和无衬线后备字体。

**Label/Mono Font:** 数字使用 ui-monospace、SFMono-Regular、Consolas 和等宽后备字体，并启用等宽数字，避免数值变化时跳动。

### Hierarchy

- **Display**：目录页大标题使用自适应字号，允许主动换行，行距紧于正文。
- **Headline**：课程问题标题使用自适应字号、粗体与轻微收紧的字距；窄屏课程标题收为（25px）。
- **Title**：段落标题以中等粗细建立层级；常规二级标题使用 frontmatter 的 title 角色，三级标题为（1rem / 650）。
- **Body**：基础正文字号与行高见 body 角色；课程解释通常为（14px），介绍文字为（17px）。解释段落最长约（75ch）。
- **Label**：按钮和标注通常为（13px），教学附注为（11px）。窄屏步骤标签为（11px），保持短句。
- **Number**：二维桌面算式使用 number 角色，中小屏为（17px）；四维桌面算式为（17px），手机为（15px）。二维坐标数值保留三位小数，四维生成与相加保留六位小数以便核对。单位圆旁坐标计算常规为（19px / 600），双圆模式为（17px）；完整位置编码为（20px），不超过 620px 时为（16px）。
- **Vector**：四维向量在前后两对分量之间允许换行，每对内部不拆开；仅使用一组方括号表示一个完整向量。位置格、字词、查询、算式与输出沿用同一种阅读规则。

## Layout

页头、主内容与页脚共用居中容器，最大宽度为（1120px），桌面左右内边距为（32px）。页头以品牌和仓库链接分居两侧，底部分隔线延续页面秩序。目录条目使用预览与文字两栏；课程先在同一工具行提供返回目录与维度模式，再显示问题标题、横向三步导航、当前内容和前后步骤按钮。

字词区域最大宽度为（760px），三个位置采用等宽网格。位置标签、字词和操作按钮逐列对齐。桌面算式将三组数据横向排列，中间保留加号与等号。关注计算采用两栏表格对照；位置生成器将单位圆与坐标计算并排，区域最大宽度为（890px），两栏间距为（30px）。四维生成页将快、慢两组圆并排，间距为（30px），每组内部依次显示圆和坐标数值；完整四维编码在两组下方共用一块浅绿结果面。固定编码表最大宽度为（800px），所选位置用浅绿底突出。

- **不超过（760px）**：外边距缩为（20px），品牌和步骤内容收紧；仓库链接隐藏可见文字，保留图标与完整无障碍名称。四维算式改为单列，最大宽度（600px），隐藏独立运算符与补充小字；每块内边距为（12px 14px）。
- **不超过（620px）**：二维单位圆与坐标计算改为单列，sin、cos 数值并排；四维快慢圆改为单列，各圆数值纵向排列。固定编码表各行的标签和数字上下排列。
- **不超过（540px）**：外边距缩为（16px），页头高度降为（72px）；品牌分两行，步骤编号位于文字上方。目录和关注对照改为单列；查询按钮等宽，说明与查询向量上下排列。四维汇总允许标题与向量折行。页脚入口自动换行。
- **手机二维算式**：三组数字改为最大宽度（360px）的三行数据条，每行左侧短标签、右侧等宽数字；内边距为（9px 13px），最小高度为（43px）。隐藏独立运算符和补充小字，以“词向量”“位置 n 的编码”“输入向量”保留运算顺序与语义。
- **手机四维算式**：每块改为标签在上、向量在下，四个分量可按两对换行。位置按钮紧接字词，三组向量紧接操作区；在（390 × 844px）视口滚动到操作区后，按钮与三组结果可同时观察。

## Elevation & Depth

页面不使用投影。层次来自底色、白色或浅语义色数据面、细分隔线和留白。选中状态通过颜色、边线或下划线表达，不抬升组件。

## Shapes

常用控件采用小圆角（control）；字词格与桌面算式采用较大圆角（surface），单位圆旁的编码结果使用中间圆角（coordinate-result）。步骤编号是圆形。边框保持细线，开放的说明区不额外包成卡片。手机算式使用较小圆角，与紧凑的数据条形态一致。

## Components

### Buttons

主要操作为蓝底白字，次要操作为透明底、灰蓝文字和细边框；两者最小高度均为（44px），常规内边距为（10px 15px）。悬停使用对应状态色。禁用按钮透明度为（.42），不显示可点击指针。搬字位置按钮与查询条件以浅蓝底、蓝色文字和蓝色边框表达 `aria-pressed` 状态；生成规则中的位置按钮使用绿色文字、浅绿底与绿色边框表达相同状态。

按钮、链接、输入和展开控件的键盘焦点统一使用蓝色实线轮廓（3px），向外偏移（4px）。保留轮廓，不以颜色变化替代焦点。

### Navigation

页头品牌链接返回目录；仓库链接持续保留“打开配套代码仓库”的无障碍名称。图标为 SVG，装饰图标不进入朗读内容。页面底部以导航分组保留“公众号文集”和“Quaily”链接，“小红书：FuniqLab”显示为普通文字。返回目录旁的“二维”“四维”使用按钮组；选中模式沿用浅蓝底、蓝色边框和文字。三步导航为 tablist，选中步骤以蓝色文字、圆形编号和底部线标记；支持左右方向键、Home 和 End 切换并移动焦点。

### 三步阅读演示

第一步“先生成位置数字”：四维先说明“两组坐标组成一个位置向量，再与词向量逐分量相加”的用途。用按钮选择位置 0、1、2，并明确位置编号记为 p。单位圆半径固定为 1，按“竖直 sin、水平 cos”的顺序记录坐标。二维展示角度 p 的一组圆；四维同时展示快圆 p 和慢圆 p/100，前两个分量来自快圆，后两个来自慢圆，完整编码在两组下方显示，先标明 [快圆 sin, 快圆 cos, 慢圆 sin, 慢圆 cos] 的排列顺序，再显示该编码与“猫”的词向量相加后的输入向量。固定表持续列出三个位置的编码，当前行以浅绿底突出。展开区域用位置 0 与 44 的快慢坐标说明周期性、多种转速与有限精度的边界。

第二步“再搬字、做相加”：位置格上方持续列出固定编码，字词格内列出各自的词向量。点击按钮让“猫”与目标字交换，同一模式内词向量保持不变，与新位置编码逐分量相加。二维“猫”的教学词向量为 [2, 1]；四维使用 Day 76 的 [1, 0, 1, 0]，位置 0 的输入为 [1, 1, 1, 1]，位置 2 的输入保留六位小数为 [1.909297, −0.416147, 1.019999, 0.999800]。三色算式以礼貌的实时区域整体播报。判断题以选中状态、勾选图标和文字反馈回应操作。

第三步“最后计算关注比例”：先定义输入分量与 Query、Key、Value 的作用，再提供三个示例查询。二维查询为 [1, 0]、[0, 1]、[1, 1]，四维为 [1, 0, 0, 0]、[0, 0, 1, 0]、[1, 1, 1, 1]。当前公式展开每个分量与查询系数的乘法，点积按维数除以 √2 或 √4 = 2，并用未加位置的“猫”同步给出算例。两侧对照共享同一查询和字词排列。表格逐字列出输入向量 K/V、分数、e 的分数次幂和“Softmax 后权重”，下方显示同维数的完整汇总。展开后可核对全部三个 Value 乘权重后的逐分量贡献；四维所有分量参与匹配、加权与输出，显示时才四舍五入。

三步及两种维度共享“猫”的当前位置，切换模式保留所在步骤和字词排列，并将查询重置为目标模式的第一项。第一步选择编号也会移动“猫”，后续步骤沿用相同位置。底部按钮提供上一步和下一步，第一步禁用“上一步”，最后一步提供返回目录入口。当前步骤只显示对应内容。

### 字词与数字图解

位置格固定，字词按对象身份移动。被观察的“猫”使用浅蓝底和蓝字，其他字使用白底灰字；各字下方保留自己的词向量，位置格上方保留绿色固定编码。移动采用（620ms）且曲线为 `cubic-bezier(.16,1,.3,1)` 的轨迹动画；关注条以相同时间和曲线改变宽度。

系统开启减少动态效果时，字词直接到达新位置，所有 CSS 动画与过渡缩短至（.001ms）。数字、标签和状态仍即时更新，理解结果不依赖动画。

### Inputs / Fields

维度模式、位置生成与读取条件均使用原生按钮组，`aria-pressed` 表示选中项。快慢圆对照位于独立详情区域内。单位圆 SVG 的无障碍名称包含当前弧度和横纵坐标，坐标结果使用礼貌播报；图中轴、数值与文字标签说明坐标关系。

## Do's and Don'ts

### Do:

- **Do** 保持字词蓝、位置绿、相加结果紫的含义，并为每组数据保留文字标签。
- **Do** 让位置操作与主要变化相邻，手机按维度使用三行紧凑算式或标签在上的四维算式。
- **Do** 为键盘焦点、选中状态、数值更新和减少动态效果保留明确反馈。
- **Do** 使用中文操作短句与等宽数字，直接展示核心演算，逐项扩展说明使用可展开内容；四维向量仅在分量对之间换行。

### Don't:

- **Don't** 把演算示例描述成真实模型训练结果。
- **Don't** 只用颜色或动画传达位置和结果的变化。
- **Don't** 手机隐藏仓库链接文字时丢失其无障碍名称。
- **Don't** 用装饰动画分散对字词移动和数值变化的观察。
