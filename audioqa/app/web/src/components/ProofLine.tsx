import { type RefObject, useEffect, useRef } from "react";

interface Props {
  article: RefObject<HTMLElement | null>;
  phrase: number;
  clip: number;
  line: number;
  color: number;
}

const CORNER = 12;
const NEAREST_EDGE = 9;
const WIDEST_EDGE = 24;

function route(article: HTMLElement, { phrase, clip, line }: Props) {
  const said = article.querySelector(`[data-phrase="${phrase}"]`);
  const quote = article.querySelector(`[data-clip="${clip}"]`);
  const word = quote?.querySelector(`[data-line="${line}"] .hit`) ?? quote?.querySelector(".hit");
  const bubble = word?.closest(".bubble");
  const last = said ? [...said.getClientRects()].at(-1) : undefined;
  if (!word || !bubble || !last) return null;
  const box = article.getBoundingClientRect();
  const target = word.getBoundingClientRect();
  const free = ((article.parentElement?.clientWidth ?? box.width) - box.width) / 2 - 10;
  const edge = box.width + Math.min(WIDEST_EDGE, Math.max(NEAREST_EDGE, free));
  const from = { x: last.right - box.left - 2, y: last.bottom - 1 - box.top };
  const to = { x: bubble.getBoundingClientRect().right - box.left, y: target.top + target.height / 2 - box.top };
  const r = Math.max(0, Math.min(CORNER, edge - to.x - 1, edge - from.x, (to.y - from.y) / 2));
  const path =
    `M${from.x},${from.y}H${edge - r}Q${edge},${from.y} ${edge},${from.y + r}` +
    `V${to.y - r}Q${edge},${to.y} ${edge - r},${to.y}H${Math.min(to.x + 4, edge - r)}`;
  return { path, to };
}

export function ProofLine(props: Props) {
  const path = useRef<SVGPathElement>(null);
  const dot = useRef<SVGCircleElement>(null);
  const { article } = props;

  useEffect(() => {
    const element = article.current;
    if (!element) return;
    const draw = () => {
      const found = route(element, props);
      path.current?.setAttribute("d", found?.path ?? "");
      dot.current?.setAttribute("cx", String(found?.to.x ?? -99));
      dot.current?.setAttribute("cy", String(found?.to.y ?? -99));
    };
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(element);
    return () => observer.disconnect();
  });

  return (
    <svg className={`proof-line color-${props.color}`} aria-hidden="true">
      <path ref={path} pathLength={1} />
      <circle ref={dot} r={5} />
    </svg>
  );
}
