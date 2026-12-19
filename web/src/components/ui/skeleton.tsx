// Grey placeholder shapes shown while data is loading. They pulse gently, are hidden
// from screen readers, and keep the page from jumping when the real content arrives.

type SkeletonProps = { className?: string };

export function Skeleton({ className = "" }: SkeletonProps) {
  return (
    <div
      aria-hidden="true"
      data-testid="skeleton"
      className={`bg-sand animate-pulse rounded-xl ${className}`}
    />
  );
}

export function ProductCardSkeleton() {
  return (
    <div aria-hidden="true">
      <Skeleton className="aspect-[3/4] rounded-2xl" />
      <Skeleton className="mt-3 h-3.5 w-3/4" />
      <Skeleton className="mt-2 h-3 w-1/2" />
    </div>
  );
}
