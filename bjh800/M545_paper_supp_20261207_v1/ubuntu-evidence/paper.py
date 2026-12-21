from pathlib import Path
from copy import deepcopy
import os,sys
import pandas as pd,numpy as np
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt,Cm,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from jobspec import R
T=R/'tables';O=Path(os.getenv('M545_OUTPUTS',R.parents[2]/'outputs'))
src=O/'M545_步履式挖掘机盲走底盘调平控制_图1和图2b修订版.docx'
dst=O/'M545_盲走底盘调平控制_补实验修订稿.docx'
d=Document(src);old=list(d.paragraphs);anchor=old[65];s=pd.read_csv(T/'summary.csv').set_index(['group','protocol']);ms=pd.read_csv(T/'multiseed_summary.csv').set_index(['label','protocol']);test=pd.read_csv(T/'multiseed_paired.csv');ratio=pd.read_csv(T/'oracle_bootstrap.csv').set_index(['protocol','metric']);pairs=pd.read_csv(T/'paired_map_effects.csv')
def row(g,p='road'):return s.loc[g,p]
def val(g,k,p='road'):return row(g,p)[k]
def pm(r,k,n=2):return f'{r[k+"_mean"]:.{n}f} ± {r[k+"_sd"]:.{n}f}'
def num(x,n=2):return f'{x:.{n}f}'
def place(el):anchor._p.addprevious(el)
def para(text,style='Body Text'):
 p=d.add_paragraph(text,style=style);place(p._p);return p
def title(text):return para(text,'Heading 2')
def note(text):return para(text,'Table Note')
def cap(text):return para(text,'Table Caption')
def fig(stem,txt):
 p=para('','Captioned Figure');p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run().add_picture(str(R/'figures'/(stem+'.png')),width=Cm(14.5));return para(txt,'Image Caption')
def table(headers,values,widths):
 grid=d.add_table(rows=0,cols=len(headers));place(grid._tbl);grid.autofit=False;grid.alignment=WD_TABLE_ALIGNMENT.CENTER
 section=d.sections[0];limit=(section.page_width-section.left_margin-section.right_margin)/Cm(1)
 widths=[w*min(1,limit/sum(widths)) for w in widths]
 margins=OxmlElement('w:tblCellMar')
 for side in ('left','right'):
  e=OxmlElement('w:'+side);e.set(qn('w:w'),'50');e.set(qn('w:type'),'dxa');margins.append(e)
 grid._tbl.tblPr.append(margins)
 for col,w in zip(grid.columns,widths):col.width=Cm(w)
 for i,data in enumerate([headers]+values):
  cells=grid.add_row().cells
  trpr=grid.rows[-1]._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
  if not i:trpr.append(OxmlElement('w:tblHeader'))
  for j,(cell,x,w) in enumerate(zip(cells,data,widths)):
   cell.width=Cm(w);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   p=cell.paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 else WD_ALIGN_PARAGRAPH.CENTER
   pf=p.paragraph_format;pf.space_before=Pt(2);pf.space_after=Pt(2);pf.first_line_indent=Pt(0);pf.line_spacing=1.10;pf.keep_with_next=i<len(values)
   p._p.get_or_add_pPr().ind.set(qn("w:firstLineChars"),"0")
   rr=p.add_run(str(x));rr.bold=i==0;rr.font.name='Liberation Serif';rr.font.size=Pt(8.4)
   rr._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'宋体')
   tcpr=cell._tc.get_or_add_tcPr();br=OxmlElement('w:tcBorders');tcpr.append(br)
   if i in (0,len(values)):
    for side in (('top','bottom') if i==0 else ('bottom',)):
     el=OxmlElement('w:'+side);el.set(qn('w:val'),'single');el.set(qn('w:color'),'486373');el.set(qn('w:sz'),'8' if side=='top' or i else '4');br.append(el)
 return grid
def replace_text(p,a,b):
 for r in p.runs:
  if a in r.text:r.text=r.text.replace(a,b);return
 raise ValueError(a)
def rg(g):
 a,b=row(g),row(g,'keys');return [f'{int(a.fin)}/192',f'{a.rms:.3f}',f'{a.loss:.1f}',f'{int(b.fin)}/36',f'{b.rms:.3f}',f'{b.loss:.1f}']
H=['控制器','道路\n完成','倾角\n(°)','失载\n(s)','按键\n完成','倾角\n(°)','失载\n(s)'];widths=[3.1,1.75,1.65,2.05,1.75,1.65,2.15]
PD=next(x for x in s.index.levels[0] if x.startswith('archive/PD_'))
base='stress/nominal';A='archive/site_ars';P='archive/site_ppo';new='foot/clear-fresh';orignew='foot/clear-original'
stat=ms.loc[('full-ars','road')];stp=ms.loc[('full-ppo','road')]
# The original media, equations and citations elsewhere remain intact.
old[4].text=(f'针对 14.63 t 级 M545 步履式挖掘机的低速轮行，本文在 MuJoCo 中研究仅凭车身惯性测量与支腿编码器反馈的底盘调平方法。策略将横滚、俯仰与对角扭转指令分配至四条支腿，21 个结构化增益与残差网络合计 536 个参数。冻结发布模型在 96 张地图的 192 场道路跟随中全部完赛，单场倾角均方根的均值为 {val(A,"rms"):.3f}°，任一轮法向载荷低于 100 N 的累计时间为 {val(A,"loss"):.1f} s；同一模型在 36 张独立按键地图上全部完成指令。相同道路上，仅用惯性反馈的解析 PD 完成 {int(val(PD,"fin"))} 场，累计失载 {val(PD,"loss"):.1f} s。三条独立训练链中，等回合预算下末段 ARS 与 PPO 的道路失载分别为 {pm(stat,"loss",1)} s 和 {pm(stp,"loss",1)} s（均值 ± 种子间标准差）。展开工作装置并增加 1,500 kg 铲斗载荷时，冻结策略的失载时间占比由 {val(base,"losspct"):.2f}% 升至 {val("stress/extended_1500","losspct"):.2f}%。删除对角代理后，三种子道路失载升至 {pm(ms.loc[("nodiag-ars","road")],"loss",1)} s；改用真实轮载输入时为 {pm(ms.loc[("oracle-ars","road")],"loss",1)} s。结果限于刚性地面仿真，尚未在实车验证。')
replace_text(old[7],'从而防止整机倾覆并维持驱动轮附着力','有助于减小倾覆风险并维持驱动轮附着力')
old[9].text='低速轮行时，倾角很小并不保证四个车轮均有足够支承。控制器若只使用惯性测量和关节编码器，就需要从姿态变化和支腿跟踪误差中提取与轮载有关的信息。四腿独立输出还允许整车同步升降，而去掉这一自由度会限制高度调节。本文比较这两种动作表示，并在相同地图上检验对角观测与残差分支对倾角和失载的影响。'
replace_text(old[10],'在不接入轮载传感器的前提下实现对角失载感知','向策略提供与对角支承有关的间接信号')
replace_text(old[67],'这一快速收敛得益于 21 维奇对称特征空间的强结构化先验以及成对正负扰动共享同一地形与驾驶轨迹所带来的低梯度方差','该阶段只搜索 21 个增益，成对正负扰动使用相同的初始地图与驾驶方式')
replace_text(old[67],'PPO 在保持平稳过渡的同时进一步吸收横滚、俯仰与对角扭转之间的跨模态非线性交互，','PPO 联合更新增益与跨模态残差，')
replace_text(old[70],'由于复合工地回报方差骤增且离散失载惩罚梯度噪声较大，','')
replace_text(old[87],'同频激活，印证了基于关节跟踪误差构造的对角代理量（式','同时出现。策略此时使用基于关节跟踪误差的代理量（')
replace_text(old[87],'）确实能在无轮载传感器条件下有效触发抗扭调平','），单条轨迹不能确定该代理对防失载的贡献')
replace_text(old[87],'（回合均值 0.09）：奇对称主干承担了绝大部分主控制律与大冲击纠偏任务，而冻结的残差网络则作为小幅、平滑的跨模态非线性修正叠加其上，这在机理上解释了为何阶段 3 仅微调 21 维主干增益即可在复杂工地上超越全参数 PPO。','（回合均值 0.09）。这两个数值只反映该回合各分支的输出幅值。删除残差并重新训练后的闭环表现见第 5.7 节。')
replace_text(old[89],'显示 21 参数奇对称主干主导大幅调平而 515 参数残差 MLP 提供小幅非线性补偿','该图只比较两路输出的幅值')
for par in old:
 for x,y in zip(par.runs,par.runs[1:]):
  if y.text.startswith('式（') and x.text.endswith('式'):x.text=x.text[:-1]
old[70].add_run(' 两条归档分支使用不同主机与采样配置，这些秒数只描述当次端到端运行，不能单独归因于优化器。')
replace_text(old[63],'每场测试均并行对比三个控制器','原始发布测试对比三个控制器')
replace_text(old[107],'可直接部署于工业 PLC 或嵌入式微控制器','该计时未覆盖感知、通信及控制器硬件，部署前仍需在目标设备上测量端到端延迟')
title('4.3 配对基线、训练重复与压力测试')
para('归档的第一阶段增益、第二阶段策略与第三阶段两个候选均按第 4.1 节的路线和按键协议重新评测。解析基线将两个姿态轴的无量纲误差和角速度分别乘以比例及微分增益，取负反馈并经双曲正切限幅，对角指令恒为零。两个轴共用一对增益。比例增益 0.5、1.5、3.0 与微分增益 0.15、0.6、1.4 的九种组合仅在原 24 张验证图上比较，选中 1.5 与 1.4；随后冻结。全部控制器使用相同的车轮驾驶器、支腿速度限制与行程边界。')
para('有轮载对照保留双分支结构，使用非负轮载归一化后的对角载荷差，按 0.18 缩放，并用其时间差取代原代理变化率。纯 PPO 的 16 维输入为两个姿态角、两个角速度、四条腿各自的跟踪误差、偏转及上一滤波指令；两层各 64 单元的网络直接输出四个独立支腿命令，部署策略有 5,508 个参数（不计训练探索方差）。独立动作的变化代价取四腿平方和的四分之一，与零共同升降时的模态动作代价一致。纯 PPO 从零在复合工地训练 320 轮，每轮 24 条轨迹。其观测和输出均无需使用三模态分配。')
para('完整策略、去对角代理、有轮载策略和纯 PPO 各用三个独立训练种子（101、202、303）。每条完整链从零开始，第三阶段从该链同一阶段 2 检查点分别运行 88 轮 ARS 和 88 次 PPO，每轮 24 条轨迹，保障回合预算一致；实际控制步数和计时另存训练资源表。主要重复实验由北京机的 CPU 并行运行 MuJoCo，PPO 的反向传播与网络更新在 A100 上完成，ARS 的成对扰动和回报汇总在 CPU 上完成。同流程去残差消融已在本机 CPU 完成；其后，取消地形课程与从零结构 PPO 的辅助实验由本机采样，将轨迹传至北京 A100 更新网络。日志时间包含采样、更新与验证，跨主机的秒数不作为算法速度对照。道路差值以地图为单位重采样，每张图的两种驾法同时进入同一 bootstrap 样本（10,000 次）。按键试验按单图配对。跨种子报告样本标准差及三对差值的双侧精确符号翻转检验，16 项预定检验用 Holm 校正。原文逐驾驶回合的检验保留为原始描述，不能代替地图或训练种子层面的推断。')
resources=pd.read_csv(T/'training_resources.csv')
chains=[resources[(resources.family_seed==f'full-{rep}')&resources.stage.isin(['s1','s2','ars'])] for rep in (101,202,303)]
assert all(len(x)==3 and x.episodes.sum()==7680 for x in chains)
counts=[x.train_steps.sum()/1e6 for x in chains];minutes=[x.elapsed_s.sum()/60 for x in chains]
para(f'以末段采用 ARS 的三条完整重训链为例，每个种子采集 7,680 条训练轨迹，共 {min(counts):.2f} 至 {max(counts):.2f} 百万个 20 Hz 控制步。各阶段日志计时相加为每个种子 {min(minutes):.1f} 至 {max(minutes):.1f} 分钟，含验证，不含排队与最终留出评测。ARS 与 PPO 两个末段分支共享前两阶段，计算总采集量时不重复计入。')
para('冻结发布权重在 28 个工况下逐一复评。工作装置测试固定两种姿态；展开工况将大臂与斗杆的相对俯仰角设为 −35° 与 50°，在铲斗局部中心增加 0、500、1,000 或 1,500 kg 的质量和相应转动惯量。其余工况分别改变 IMU 恒定偏置、IMU 白噪声、四编码器白噪声、支腿指令延迟、液压时间常数或轮地摩擦系数。噪声只作用于观测链，姿态与轮载指标按物理真值计算。结束较早的回合仍计入，失载同时给出绝对时长与占已观测时间的比例。')
anchor=old[108]
title('5.6 解析控制、纯 PPO 与各阶段留出性能')
cap('表 5　归档阶段与解析控制在相同留出地图上的表现。')
table(H,[[l]+rg(g) for l,g in [('固定支腿','control/hold'),('旧版策略','control/legacy'),('解析 PD',PD),('阶段 1 ARS','archive/phase1'),('阶段 2 PPO','archive/phase2'),('阶段 3 PPO',P),('发布版 ARS',A)]],widths)
note('倾角为单场 RMS 的算术均值。失载为任一轮低于 100 N 的累计秒数。表 5 为本次同机复评，表 2 和表 3 为首发归档，浮点差异可在长时接触轨迹上累积。')
e=pairs[(pairs.a==A)&(pairs.b==P)&(pairs.protocol=='road')&(pairs.metric=='loss')].iloc[0]
para(f'两份阶段 3 候选均完成全部道路测试。发布版与全参数 PPO 的累计失载分别为 {val(A,"loss"):.2f} s 和 {val(P,"loss"):.2f} s，单场配对差为 {e.mean_delta:.3f} s（地图聚类 95% 区间 {e.lo:.3f} 至 {e.hi:.3f} s）。按键测试中，两者平均倾角 RMS 分别为 {val(A,"rms","keys"):.3f}° 与 {val(P,"rms","keys"):.3f}°。解析 PD 在道路上完成 {int(val(PD,"fin"))}/192 场；它依靠姿态反馈调节左右和前后高度，缺少针对对角支承差的控制通道。')
cap('表 6　三次独立训练在两类留出任务上的均值与种子间标准差。')
labels=[('完整 · ARS','full-ars'),('完整 · PPO','full-ppo'),('去对角代理','nodiag-ars'),('真轮载输入','oracle-ars'),('纯 MLP-PPO','direct_ppo-ppo')]
rr=[]
for l,k in labels:
 a,b=ms.loc[k,'road'],ms.loc[k,'keys'];rr.append([l,pm(a,'fin',1),pm(a,'rms',3),pm(a,'loss',1),pm(b,'fin',1),pm(b,'rms',3),pm(b,'loss',1)])
table(H,rr,[2.35,1.8,2.25,2.6,1.60,2.20,2.7])
note('道路与按键每个训练种子分别运行 192 与 36 场。完成列为完成场数。标准差表示重新训练造成的离散程度。')
bf=ms.loc['full-ars','road'];pp=ms.loc['direct_ppo-ppo','road'];pg=test[(test.b=='full-ppo')&(test.protocol=='road')&(test.metric=='loss')].iloc[0]
para(f'等预算重复中，完整 ARS 与全参 PPO 的道路失载平均配对差为 {pg["mean"]:.1f} s（ARS 减 PPO），精确双侧 p = {pg.p_exact:.3f}。三个训练种子下，最小可达双侧 p 为 0.25，不能据此宣称算法普遍占优。直接输出四腿的纯 PPO 在道路上的失载为 {pm(pp,"loss",1)} s，平均倾角 RMS 为 {pm(pp,"rms",3)}°；完整 ARS 分别为 {pm(bf,"loss",1)} s 与 {pm(bf,"rms",3)}°。两项指标反映轮胎支承和车身姿态，须分别比较。两种模型的容量和训练流程也不同，组件归因需结合表 7。')
def oracle_text(m):
 x=ratio.loc[('road',m)];return '分母或不确定区间不稳定' if not np.isfinite(x['lo']) else f'{100*x.ratio:.1f}%（探索性区间 {100*x.lo:.1f}% 至 {100*x.hi:.1f}%）'
para('将固定支腿作为共同参照，以盲走策略和真轮载策略各自相对该参照的改善计算收益保留率。道路倾角的结果为'+oracle_text('rms')+'，道路失载为'+oracle_text('loss')+'。固定支腿本身的失载很长，以上比值对两个有效控制器之间的差距不敏感，原始秒数见表 6。轮载策略也经过有限预算的训练，其成绩只代表这一有额外传感信息的实现。')
fig('fig11_learning','图 11　三次独立训练的验证回报。线为训练种子均值，色带为 ±1 个样本标准差。前两段使用温和地形验证，末段与直接四腿 PPO 使用复合工地验证，不宜跨图比较回报绝对值。')
title('5.7 策略组件与地形课程的消融')
cap('表 7　固定训练种子 101 的同图消融。')
variants=[('完整模型','full','ars'),('去对角代理','nodiag','ars'),('全程仅增益 ARS','gainonly','ars'),('同流程去残差','nores','ars'),('残差随机初始化','randinit','ars'),('四项线性基','linear','ars'),('四腿直接分配','direct_struct','ars'),('全程复合地形','noschedule','ars'),('从零纯 ARS','nocurr_ars','ars'),('从零结构 PPO','nocurr_ppo','ppo')]
table(H,[[name]+rg(f'model/{fam}-101-{alg}') for name,fam,alg in variants],widths)
note('四项线性基删除三个非线性奇函数，仍保留线性奇对称。直接分配保留模态观测，将输出替换为四腿独立结构头，参数数目也发生变化。纯四腿 MLP-PPO 另见表 6。')
def delta(f,k,p='road'):return val(f'model/{f}-101-ars',k,p)-val('model/full-101-ars',k,p)
para(f'只删除残差、保持三阶段优化器顺序时，道路平均倾角变化 {delta("nores","rms"):+.3f}°，累计失载变化 {delta("nores","loss"):+.1f} s。全程改用 21 参数 ARS 时同时改变了优化器，不能将两组差异全部算作残差贡献。删除对角代理及其差分后，三种子道路累计失载为 {pm(ms.loc["nodiag-ars","road"],"loss",1)} s，占观测时长 {ms.loc["nodiag-ars","road"]["losspct_mean"]:.2f}%；完整模型为 {bf["losspct_mean"]:.2f}%。其余关节偏转仍可能携带间接的接触信息。输出范数刻画信号幅值，组件是否有用应以相同地图上的闭环结果判断。')
initlog=lambda fam:pd.read_json(R/'remote-trained'/f'{fam}-101/s2/log.jsonl',lines=True).iloc[0].validation_reward
para(f'为区分保留残差与将其初始输出置零的作用，另以种子 101 做探索性对照。复用阶段 1 权重与同样的随机数种子，只保留残差输出层的默认随机初值，其余设置不变。阶段 2 尚未更新时，随机初值与零初值在 12 张验证图上的均值回报分别为 {initlog("randinit"):.3f} 与 {initlog("full"):.3f}。三阶段结束后，相对零初值，随机初值的道路平均倾角变化 {delta("randinit","rms"):+.3f}°，累计失载变化 {delta("randinit","loss"):+.1f} s。')
para(f'去掉非线性基与改成四腿直接分配后，相对完整策略的道路累计失载分别变化 {delta("linear","loss"):+.1f} s 和 {delta("direct_struct","loss"):+.1f} s。保留三阶段优化器而从第一阶段起就使用复合地形时，同一指标变化 {delta("noschedule","loss"):+.1f} s。从零结构 PPO 与完整模型的道路失载和倾角也呈现不同的取舍，按键重放结果单列。只有表 6 中的策略有三次独立重复；其余单种子差值用于定位影响，不能据此给出普遍的收益排序。')
title('5.8 冻结策略在载荷、传感与执行失配下的表现')
cap('表 8　各类压力测试端点与名义工况的配对结果。')
cases=[('收拢空斗','nominal'),('展开空斗','extended_0'),('收拢＋1,500 kg','folded_1500'),('展开＋1,500 kg','extended_1500'),('IMU 偏置 3°','bias3'),('IMU 噪声 0.5°','imu0.5'),('编码器噪声 0.5°','enc0.5'),('延迟 150 ms','delay3'),('滞后 0.30 s','lag0.30'),('摩擦系数 0.30','mu0.30'),('组合中档','combo_mid'),('组合重档','combo_severe')]
table(['工况','道路\n完成','倾角\n(°)','失载占比\n(%)','按键\n完成','倾角\n(°)','失载占比\n(%)'],[[n,f'{int(val("stress/"+k,"fin"))}/192',num(val('stress/'+k,'rms'),3),num(val('stress/'+k,'losspct')),f'{int(val("stress/"+k,"fin","keys"))}/36',num(val('stress/'+k,'rms','keys'),3),num(val('stress/'+k,'losspct','keys'))] for n,k in cases],widths)
note('失载占比以实际记录的运行时长为分母。提前终止缩短暴露时间，须结合完成数阅读。组合中档同时取展开带载 1,000 kg、偏置 2°、IMU 与编码器角噪声 0.3°、延迟 100 ms、液压 0.25 s 和摩擦系数 0.425；重档取上述各项最严值。各严重度的 6,384 场逐回合记录随研究包提供。')
para(f'名义、展开空斗和展开带载 1,500 kg 三个条件下，道路累计失载依次为 {val(base,"loss"):.1f}、{val("stress/extended_0","loss"):.1f} 和 {val("stress/extended_1500","loss"):.1f} s。展开带载时仍有 {int(val("stress/extended_1500","fin"))} 场完成道路任务，但轮胎接地状态已发生改变。组合重档下只完成 {int(val("stress/combo_severe","fin"))}/192 场，已观测时长内的失载占比为 {val("stress/combo_severe","losspct"):.2f}%。该试验只验证固定上装姿态下的重心与惯量变化，未加入回转、挖掘冲击或可变土体。')
fig('fig12_mechanics','图 12　工作装置、附着与液压滞后改变时的道路表现。倾角 RMS 和失载时间占比均除以同图收拢空斗名义值。阴影为配对重采样 96 张地图所得的 95% 区间；Base 指原训练范围。')
fig('fig13_sensing','图 13　传感与通信误差的道路敏感性。每图两种驾法作为一个配对单元。角度偏置依图号改变符号，IMU 角速度噪声标准差数值为角度标准差的两倍，单位为 °/s；每级控制延迟为 50 ms。')
title('5.9 后支脚离地惩罚与新地图确认')
para('从同一冻结策略出发，固定训练种子和 88 轮微调预算，分别保留原回报和加入后爪离地惩罚。仿真裁判用正运动学取得两侧后爪共四个碰撞盒的 32 个角点，并减去相应水平位置的双线性插值地面高度。最小间隙低于 0.10 m 后，新增代价为归一化欠间隙平方的 5 倍；策略输入保持不变。原测试集已经用于发现刮擦问题。额外冻结 96 张道路图和 36 张按键图，两种微调均只按验证回报选模，然后分别进入两套测试。')
cap('表 9　发布版和配对微调在原测试与新地图上的表现。')
rr=[]
for split,nl in [('original','原'),('fresh','新')]:
 for n,g in [('发布版',base if split=='original' else 'foot/blind-fresh'),('原回报微调','foot/refit-'+split),('间隙惩罚','foot/clear-'+split)]:
  for pr,short in [('road','道路'),('keys','按键')]:
   x=row(g,pr);rr.append([nl+short,n,f'{int(x.fin)}/{int(x.n)}',f'{x.rms:.3f}',f'{x.loss:.1f}',int(x.rear),int(x.other)])
table(['地图','策略','完成','倾角 (°)','失载 (s)','后爪触地\n场数','其他触地\n场数'],rr,[1.7,2.9,1.8,1.8,2.2,1.95,1.8])
para(f'原道路集上，加入间隙惩罚后的后爪触地为 {int(val(orignew,"rear"))}/192；相同起点、相同预算的原回报微调为 {int(val("foot/refit-original","rear"))}/192。在新道路集上，两者分别为 {int(val(new,"rear"))}/192 与 {int(val("foot/refit-fresh","rear"))}/192，发布模型为 {int(val("foot/blind-fresh","rear"))}/192。新集上间隙方案与配对微调的累计失载分别为 {val(new,"loss"):.1f} s 和 {val("foot/refit-fresh","loss"):.1f} s。间隙项在两套道路上均未减少后爪触地次数，未达到每 192 场至多 1 场的目标。该权重未替换发布模型。')
title('5.10 GPU 物理后端的独立复核')
gg=pd.read_csv(T/'gpu_backend.csv').set_index('protocol');gr=gg.loc['road'];gk=gg.loc['keys']
para(f'为检验计算后端对接触指标的影响，将相同的 M545 模型、高度场、冻结权重与驾驶器移至四张 A100 上的 MuJoCo Warp 3.12.0。GPU 以 200 Hz 积分碰撞与约束，本体策略按 20 Hz 闭环更新。默认每个高度场几何对的 50 个接触候选在预试中发生溢出，复核仅在测试进程中将该容量扩至 128；未改动车轮、支腿约束或地形分辨率。道路 {int(gr.n)} 场中有 {int(gr.overflow_runs)} 场触发数值溢出标志；按键 {int(gk.n)} 场中为 {int(gk.overflow_runs)} 场。')
cap('表 10　相同冻结策略在两种物理后端的独立闭环结果。')
table(['任务','物理后端','完成场数','平均倾角 RMS (°)','累计失载 (s)','失载占比 (%)'],[[lb,nm,f'{int(q[k+"_fin"])}/{int(q.n)}',num(q[k+'_rms'],3),num(q[k+'_loss'],2),num(q[k+'_losspct'])] for pr,lb in [('road','道路'),('keys','按键')] for q in [gg.loc[pr]] for k,nm in [('cpu','原生 MuJoCo'),('gpu','MuJoCo Warp')]], [1.65,3,2.15,2.65,2.55,2.1])
para(f'以完成状态一致、倾角 RMS 绝对差不超过 0.25°、失载占比绝对差不超过 1 个百分点且无数值溢出作为逐场门槛，满足条件的道路回合为 {int(gr.within_limits)}/{int(gr.n)}，按键回合为 {int(gk.within_limits)}/{int(gk.n)}。该门槛只用于本研究后端核查。表 5 至表 9 保留原生 MuJoCo 作为共同物理后端，未将两种求解器的轨迹合并，也未据此推定实车等价性。')
old[108].text='5.11 研究局限与适用范围'
old[109].text='研究对象为刚性地面上低速滚动调腿的 M545 仿真模型。低摩擦系数只改变库仑接触，不产生泥土沉陷；静态铲斗载荷也不能代表物料流动、臂架展开过程或挖掘反力。固定偏置与独立白噪声没有覆盖真实传感器的温漂、相关噪声和故障。三个独立种子能揭示方向是否一致，但统计精度仍然有限。离地代价使用碰撞盒角点和插值高程，在实体支脚变形或接触几何不同的机械上仍需重新标定。尚无实车、缩比样机或工业控制器闭环试验。'
old[111].text=(f'在相同留出地图上，M545 冻结本体策略完成全部 192 场道路任务与 36 场按键任务。道路累计失载为 {val(A,"loss"):.1f} s，解析 PD 为 {val(PD,"loss"):.1f} s。独立重训后，末段 ARS 与全参 PPO 的相对效果须按倾角、失载及驾驶方式分别判断。去掉对角代理后，三次独立训练均出现长时轮胎失载。纯四腿 PPO 的道路失载为 {pm(pp,"loss",1)} s，倾角 RMS 为 {pm(pp,"rms",3)}°；完整盲走策略则为 {pm(bf,"loss",1)} s 和 {pm(bf,"rms",3)}°。两类控制器体现了车身调平与轮胎支承之间的取舍。单种子消融未显示残差网络对两项指标均有净收益。铲斗前伸带载使接地恶化，后支脚软约束在新道路集上的触地结果为 {int(val(new,"rear"))}/192。本文结论限于所测地形、载荷、传感误差和液压参数范围。')
d.save(dst);print(dst)
