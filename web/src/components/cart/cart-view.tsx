"use client";

import Link from "next/link";

import { formatPrice, ProductImage, Skeleton } from "@/components/ui";
import {
  cartCount,
  cartSubtotal,
  MAX_QUANTITY,
  type CartLine,
} from "@/lib/cart";
import { updateCart, useCart } from "@/lib/cart-store";

/**
 * "Your cart": the rows on the left (picture, name, colour, Remove, a - 1 +
 * stepper and the row's price) and the Summary box on the right with a
 * Checkout button that is turned off, because this is a demo store.
 */
export function CartView() {
  const cart = useCart();

  if (cart === null) return <CartViewSkeleton />;

  const count = cartCount(cart);
  if (count === 0) return <EmptyCart />;

  const subtotal = cartSubtotal(cart);
  return (
    <>
      <CartHeading note={`${count} item${count === 1 ? "" : "s"}`} />
      <div className="mb-14 grid gap-8 lg:grid-cols-[1fr_380px] lg:gap-12">
        <ul aria-label="Items in your cart">
          {cart.lines.map((line) => (
            <CartRow key={line.productId} line={line} />
          ))}
        </ul>
        <Summary subtotal={subtotal} />
      </div>
    </>
  );
}

function CartHeading({ note }: { note: string }) {
  return (
    <div className="mb-6 lg:mb-8">
      <h1 className="text-[28px] font-semibold tracking-tight sm:text-[32px]">
        Your cart
      </h1>
      <p className="text-muted mt-2 text-xs">{note}</p>
    </div>
  );
}

function CartRow({ line }: { line: CartLine }) {
  const href = `/product/${line.productId}`;
  return (
    <li className="border-line grid grid-cols-[80px_1fr] items-center gap-x-4 gap-y-3 border-b py-[18px] first:pt-0 sm:grid-cols-[96px_1fr_auto] sm:gap-x-[18px]">
      {/* Same link as the name next to it, so screen readers and the Tab key skip it. */}
      <Link
        href={href}
        tabIndex={-1}
        aria-hidden="true"
        className="row-span-2 sm:row-span-1"
      >
        <ProductImage
          category={line.category}
          colour={line.colour}
          className="aspect-[3/4] rounded-2xl"
        />
      </Link>
      <div className="min-w-0 self-end sm:self-center">
        <Link href={href} className="hover:text-navy font-medium">
          {line.name}
        </Link>
        <p className="text-muted mt-0.5 text-xs">{line.colour}</p>
        <button
          type="button"
          onClick={() =>
            updateCart({ type: "remove", productId: line.productId })
          }
          aria-label={`Remove ${line.name}`}
          className="hover:text-navy mt-2.5 text-xs font-medium underline underline-offset-2"
        >
          Remove
        </button>
      </div>
      {/* Phones: under the name. Wider screens: on the right of the row. */}
      <div className="flex items-center justify-between self-start sm:gap-[60px] sm:self-center">
        <QuantityStepper line={line} />
        <LinePrice line={line} className="sm:w-20 sm:text-right" />
      </div>
    </li>
  );
}

function LinePrice({
  line,
  className = "",
}: {
  line: CartLine;
  className?: string;
}) {
  // Worked out in cents, like the subtotal, so 3 x $19.99 shows $59.97.
  const total = (Math.round(line.price * 100) * line.quantity) / 100;
  return (
    <p className={`text-sm font-medium ${className}`}>{formatPrice(total)}</p>
  );
}

function QuantityStepper({ line }: { line: CartLine }) {
  const set = (quantity: number) =>
    updateCart({ type: "setQuantity", productId: line.productId, quantity });
  const button =
    "flex size-8 items-center justify-center rounded-full text-base hover:bg-sand disabled:text-[#c9c3b8] disabled:hover:bg-transparent";
  return (
    <div
      role="group"
      aria-label={`Quantity of ${line.name}`}
      className="flex h-[38px] items-center gap-1 rounded-full border border-[#e2dcd2] bg-white px-1"
    >
      <button
        type="button"
        onClick={() => set(line.quantity - 1)}
        aria-label={`One fewer ${line.name}`}
        className={button}
      >
        −
      </button>
      <span aria-live="polite" className="min-w-5 text-center text-sm">
        {line.quantity}
      </span>
      <button
        type="button"
        onClick={() => set(line.quantity + 1)}
        disabled={line.quantity >= MAX_QUANTITY}
        aria-label={`One more ${line.name}`}
        title={
          line.quantity >= MAX_QUANTITY
            ? `At most ${MAX_QUANTITY} of one product`
            : undefined
        }
        className={button}
      >
        +
      </button>
    </div>
  );
}

function Summary({ subtotal }: { subtotal: number }) {
  return (
    <aside
      aria-label="Summary"
      className="border-line h-fit rounded-[18px] border bg-white p-6"
    >
      <h2 className="mb-4 text-base font-semibold">Summary</h2>
      <dl className="text-sm">
        <div className="flex justify-between py-1.5">
          <dt className="text-muted">Subtotal</dt>
          <dd>{formatPrice(subtotal)}</dd>
        </div>
        <div className="flex justify-between py-1.5">
          <dt className="text-muted">Delivery</dt>
          <dd>Free</dd>
        </div>
        <div className="border-line mt-3 flex justify-between border-t pt-4 text-base font-semibold">
          <dt>Total</dt>
          <dd>{formatPrice(subtotal)}</dd>
        </div>
      </dl>
      <button
        type="button"
        disabled
        aria-describedby="checkout-off"
        className="bg-sand mt-6 h-[46px] w-full cursor-not-allowed rounded-full text-sm font-medium text-[#8a8a8a]"
      >
        Checkout
      </button>
      <p id="checkout-off" className="text-muted mt-3 text-center text-xs">
        This is a demo store, so checkout is turned off.
      </p>
    </aside>
  );
}

function EmptyCart() {
  return (
    <>
      <CartHeading note="0 items" />
      <section className="bg-hero mb-14 rounded-[22px] px-6 py-10 sm:px-9">
        <h2 className="text-[22px] font-semibold tracking-tight">
          Your cart is empty
        </h2>
        <p className="text-muted mt-2 text-sm">
          Items you add from a product page show up here.
        </p>
        <Link
          href="/"
          className="bg-navy mt-6 inline-flex h-[46px] items-center rounded-full px-7 text-sm font-medium text-white hover:opacity-90"
        >
          Keep shopping
        </Link>
      </section>
    </>
  );
}

/** Same layout while the browser reads the saved cart, so nothing jumps. */
export function CartViewSkeleton() {
  return (
    <>
      <CartHeading note="Loading…" />
      <div className="mb-14 grid gap-8 lg:grid-cols-[1fr_380px] lg:gap-12">
        <div>
          {[0, 1].map((i) => (
            <div key={i} className="flex items-center gap-[18px] py-[18px]">
              <Skeleton className="aspect-[3/4] w-20 rounded-2xl sm:w-24" />
              <div className="flex-1">
                <Skeleton className="h-4 w-1/2" />
                <Skeleton className="mt-2 h-3 w-1/4" />
              </div>
            </div>
          ))}
        </div>
        <Skeleton className="h-[280px] rounded-[18px]" />
      </div>
    </>
  );
}
