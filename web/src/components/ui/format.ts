// Number formatting shared by the store and the admin console.
const price = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
});

export function formatPrice(value: number): string {
  return price.format(value);
}
