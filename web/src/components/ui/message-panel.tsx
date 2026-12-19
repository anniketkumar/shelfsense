import Link from "next/link";

type MessagePanelProps = {
  /** Small line above the heading, for example "404". */
  kicker?: string;
  title: string;
  children: React.ReactNode;
  /** Extra buttons or links shown before "Back to the store". */
  actions?: React.ReactNode;
  homeHref?: string;
  homeLabel?: string;
};

// The light box used for "not found" and "something went wrong" pages:
// a heading, a short explanation and a way back.
export function MessagePanel({
  kicker,
  title,
  children,
  actions,
  homeHref = "/",
  homeLabel = "Back to the store",
}: MessagePanelProps) {
  return (
    <section className="bg-hero mx-auto my-6 max-w-[560px] rounded-[22px] px-6 py-12 text-center sm:px-10">
      {kicker && (
        <p className="text-muted mb-2 text-xs font-medium">{kicker}</p>
      )}
      <h1 className="text-[26px] leading-tight font-semibold tracking-tight">
        {title}
      </h1>
      <p className="text-muted mt-3 text-sm">{children}</p>
      <div className="mt-7 flex flex-wrap justify-center gap-3">
        {actions}
        <Link
          href={homeHref}
          className="bg-navy inline-flex h-11 items-center rounded-full px-6 text-sm font-medium text-white hover:opacity-90"
        >
          {homeLabel}
        </Link>
      </div>
    </section>
  );
}
