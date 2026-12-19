// Placeholder product picture: a soft background tinted by the product's colour and a
// line drawing of the garment type. The store shows no real photos (H&M's images
// can't be published), so every card uses this.

type Garment = "top" | "bottom" | "dress" | "shoe" | "bag";

// Line drawings on a 48 x 48 grid, one per garment type.
const SHAPES: Record<Garment, React.ReactNode> = {
  top: (
    <path d="M16 8 L8 14 L11 21 L15 19 L15 40 L33 40 L33 19 L37 21 L40 14 L32 8 Q24 13 16 8 Z" />
  ),
  bottom: <path d="M14 6 H34 L37 42 H27 L24 18 L21 42 H11 Z" />,
  dress: <path d="M19 6 H29 L28 14 L36 42 H12 L20 14 Z" />,
  shoe: <path d="M6 34 V24 L16 21 L24 27 L39 29 Q43 30 43 34 V36 H6 Z" />,
  bag: (
    <>
      <rect x="10" y="18" width="28" height="22" rx="4" />
      <path d="M18 18 V14 a6 6 0 0 1 12 0 V18" />
    </>
  ),
};

// Picks the drawing from the product's category (H&M "product group", for example
// "Garment Upper body" or "Shoes"). Anything unknown gets the top.
export function garmentFor(category: string): Garment {
  const c = category.toLowerCase();
  if (c.includes("lower body")) return "bottom";
  if (c.includes("full body")) return "dress";
  if (c.includes("shoe")) return "shoe";
  if (c.includes("accessor") || c.includes("bag")) return "bag";
  return "top";
}

// [background, line] per colour name, from the approved mockups.
const TINTS: Record<string, [string, string]> = {
  "off white": ["#f1ece3", "#b9ab94"],
  black: ["#dedbd6", "#57534d"],
  beige: ["#efe3cf", "#bca582"],
  "light blue": ["#dbe6ef", "#7f9bb5"],
  blue: ["#d5deea", "#62809f"],
  "denim blue": ["#d5deea", "#62809f"],
  natural: ["#eee5d6", "#b19c7a"],
  grey: ["#e6e5e2", "#96938d"],
  "grey marl": ["#e6e5e2", "#96938d"],
  white: ["#f3f1ed", "#bdb8ae"],
  green: ["#d7e2d8", "#5f8166"],
  "dark green": ["#d7e2d8", "#5f8166"],
  cream: ["#f3ecdd", "#bfac88"],
  khaki: ["#e4e0c9", "#958e63"],
  brown: ["#e9dbcd", "#9a7556"],
  navy: ["#d6dbe7", "#55628a"],
  "dark blue": ["#d6dbe7", "#55628a"],
};
const NEUTRAL: [string, string] = ["#efe7da", "#a89a84"]; // sand

export function tintFor(colour?: string | null): [string, string] {
  if (!colour) return NEUTRAL;
  const key = colour.toLowerCase().replace(/[-_]/g, " ").trim();
  return TINTS[key] ?? NEUTRAL;
}

type ProductImageProps = {
  category: string;
  colour?: string | null;
  className?: string;
  /** Size of the drawing, for example "w-[60%]" for a small table thumbnail. */
  iconClassName?: string;
};

export function ProductImage({
  category,
  colour,
  className = "",
  iconClassName = "w-[38%]",
}: ProductImageProps) {
  const [background, line] = tintFor(colour);
  return (
    <div
      data-testid="product-image"
      className={`flex items-center justify-center ${className}`}
      style={{ background }}
    >
      <svg
        viewBox="0 0 48 48"
        aria-hidden="true"
        className={iconClassName}
        fill="none"
        stroke={line}
        strokeWidth={1.4}
        strokeLinejoin="round"
      >
        {SHAPES[garmentFor(category)]}
      </svg>
    </div>
  );
}
