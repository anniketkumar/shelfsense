import { currentCustomerId } from "@/lib/current-customer";

/** The banner at the top of the home page; its words depend on who is shopping. */
export async function HomeHero() {
  const known = (await currentCustomerId()) !== null;
  return <HeroBanner known={known} />;
}

function HeroBanner({ known }: { known: boolean }) {
  return (
    <section className="bg-hero mb-11 rounded-[22px] px-6 py-8 sm:px-9 sm:py-10">
      <p className="text-muted mb-2 text-xs font-medium">
        {known ? "Welcome back" : "Welcome to the shelfsense demo store"}
      </p>
      <h1 className="max-w-[420px] text-[26px] leading-tight font-semibold tracking-tight sm:text-[30px]">
        {known
          ? "New picks, chosen from what you like."
          : "Pick a demo customer to see their picks."}
      </h1>
    </section>
  );
}

/** Same banner before the cookie is read, so the page doesn't jump. */
export function HomeHeroSkeleton() {
  return (
    <section
      aria-hidden="true"
      className="bg-hero mb-11 h-[132px] rounded-[22px] sm:h-[150px]"
    />
  );
}
