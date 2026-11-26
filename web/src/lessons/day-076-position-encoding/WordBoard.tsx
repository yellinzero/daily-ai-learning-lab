import { useLayoutEffect, useRef } from 'react';
import { positionCode, wordVector, WORDS, type WordId, type Dimensions } from './math';
import { VectorText } from './VectorText';

interface Props {
  order: readonly WordId[];
  dimensions: Dimensions;
  onMove: (position: number) => void;
}

/** FLIP 动画只用于追踪搬动的字；位置格子始终固定。 */
export function WordBoard({ order, onMove, dimensions }: Props) {
  const elements = useRef(new Map<WordId, HTMLDivElement>());
  const previous = useRef(new Map<WordId, DOMRect>());
  const currentPosition = order.indexOf('cat');

  function move(position: number) {
    previous.current.clear();
    for (const [id, element] of elements.current) {
      previous.current.set(id, element.getBoundingClientRect());
    }
    onMove(position);
  }

  useLayoutEffect(() => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    for (const [id, element] of elements.current) {
      const before = previous.current.get(id);
      const after = element.getBoundingClientRect();
      if (!before || reduced || !element.animate) continue;
      const dx = before.left - after.left;
      if (Math.abs(dx) < 1) continue;
      element.getAnimations().forEach(animation => animation.cancel());
      element.animate([
        { transform: `translate(${dx}px, 0)` },
        { transform: `translate(${dx / 2}px, ${id === 'cat' ? -20 : 20}px)` },
        { transform: 'translate(0, 0)' },
      ], { duration: 620, easing: 'cubic-bezier(.16,1,.3,1)' });
    }
    previous.current.clear();
  }, [order]);

  return <section className="word-board" aria-label="移动猫字观察位置变化">
    <div className="position-labels" aria-hidden="true">
      {order.map((_, position) => <span key={position}>位置 {position}<small className="number fixed-position-code" data-position-code={position}>{<VectorText values={positionCode(position, dimensions)}/>}</small></span>)}
    </div>
    <div className="word-track">
      {order.map(id => <div key={id} className={`word-token ${id === 'cat' ? 'is-cat' : ''}`}
        ref={element => { if (element) elements.current.set(id, element); else elements.current.delete(id); }}
        data-word={id}>
        <span>{WORDS[id].label}</span>
        <small className="number">字 {<VectorText values={wordVector(id, dimensions)} digits={0}/>}</small>
      </div>)}
    </div>
    <div className="position-actions" role="group" aria-label="选择猫所在的位置">
      {order.map((_, position) => <button key={position} type="button"
        aria-pressed={currentPosition === position} onClick={() => move(position)}>
        放到位置 {position}
      </button>)}
    </div>
  </section>;
}
