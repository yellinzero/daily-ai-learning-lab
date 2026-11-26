import { ArrowUpRight, CodeXml, MoveRight, RotateCw } from 'lucide-react';
import { lessons } from './lessons/registry';
import { PositionEncodingLesson } from './lessons/day-076-position-encoding/Lesson';
import { RopeLesson } from './lessons/day-077-rope/Lesson';
import { publications } from './site';

function Header() {
  return <header className="site-header"><a className="site-brand" href="/"><strong>FuniqLab</strong><span>每天学一点 AI 知识</span></a><a className="repository-link" aria-label="打开配套代码仓库" href="https://github.com/yellinzero/daily-ai-learning-lab" target="_blank" rel="noreferrer"><CodeXml size={17} aria-hidden="true" /><span>配套仓库</span><ArrowUpRight size={14} aria-hidden="true" /></a></header>;
}

function Library() {
  return <main className="library-page"><header className="library-heading"><h1>动手试一试，<br />看懂 AI 怎样计算。</h1><p>把课程里的机制拆成可以操作的小实验。每次只改一件事，观察数字和结果怎样变化。</p></header><section className="lesson-library" aria-labelledby="library-title"><h2 id="library-title">互动演示</h2>{lessons.map(lesson => <a className="lesson-entry" key={lesson.path} href={lesson.path}><div className="lesson-entry-preview" aria-hidden="true">{lesson.day === 77 ? <><span>Q</span><RotateCw size={26} /><span className="preview-position">K</span></> : <><span>猫</span><MoveRight size={26} /><span className="preview-position">位置 2</span></>}</div><div className="lesson-entry-copy"><h3>Day {lesson.day} · {lesson.title}</h3><p>{lesson.description}</p><span className="entry-action">打开演示 <MoveRight size={17} aria-hidden="true" /></span></div></a>)}</section></main>;
}

const lessonPages = { 76: PositionEncodingLesson, 77: RopeLesson };

export function App() {
  const path = window.location.pathname.replace(/\/+$/, '') || '/';
  const lesson = lessons.find(entry => entry.path === `${path}/`);
  const Page = lesson && lessonPages[lesson.day];
  document.title = lesson ? `${lesson.title} · FuniqLab` : '每天学一点 AI 知识 · FuniqLab';
  return <><Header /><div className="site-main">{path === '/' ? <Library /> : Page ? <main><Page /></main> : <main className="not-found"><h1>这里还没有演示</h1><p>请从目录选择已上线的内容。</p><a className="primary-button" href="/">返回演示目录</a></main>}</div><footer className="site-footer"><span>FuniqLab · 每天学一点 AI 知识</span><nav className="publication-links" aria-label="课程发布平台"><a href={publications.wechat} target="_blank" rel="noreferrer">公众号文集 <ArrowUpRight size={13} aria-hidden="true" /></a><span>小红书：FuniqLab</span><a href={publications.quaily} target="_blank" rel="noreferrer">Quaily <ArrowUpRight size={13} aria-hidden="true" /></a></nav></footer></>;
}
