import Link from "next/link";

type LogoProps = { href?: string; suffix?: string };

// "shelfsense" with the navy dot. The admin console adds a small "admin" after it.
export function Logo({ href = "/", suffix }: LogoProps) {
  return (
    <Link
      href={href}
      className="text-[21px] font-semibold tracking-tight whitespace-nowrap"
    >
      shelfsense
      <span
        className="bg-navy ml-0.5 inline-block size-[9px] rounded-full"
        aria-hidden="true"
      />
      {suffix && (
        <small className="ml-1.5 text-[11px] font-medium tracking-normal text-[#8a8a8a]">
          {suffix}
        </small>
      )}
    </Link>
  );
}
