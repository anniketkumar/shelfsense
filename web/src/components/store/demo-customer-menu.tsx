import { io } from "next/cache";

import { call } from "@/lib/api/client";
import { serverApi } from "@/lib/api/server";
import { currentCustomerId } from "@/lib/current-customer";
import type { DemoCustomer } from "@/lib/demo-customer";

import { CustomerSwitcher } from "./customer-switcher";

/**
 * Server part of the switcher: reads the cookie and the demo customer list
 * (GET /v1/customers/demo), then hands both to the browser part.
 * If the list can't be loaded, the switcher still offers "New visitor".
 */
export async function DemoCustomerMenu() {
  const currentId = await currentCustomerId();
  // Tells Next.js an API call follows, so it is made for each visit and never
  // baked into the page at build time.
  await io();
  const customers = await loadDemoCustomers();
  return <CustomerSwitcher customers={customers} currentId={currentId} />;
}

async function loadDemoCustomers(): Promise<DemoCustomer[]> {
  try {
    const data = await call(serverApi().GET("/v1/customers/demo"));
    return data.customers;
  } catch {
    return [];
  }
}

/** Shown while the switcher loads: an empty pill the same size. */
export function DemoCustomerMenuSkeleton() {
  return (
    <div
      aria-hidden="true"
      className="h-[42px] w-[42px] animate-pulse rounded-full border border-[#e2dcd2] bg-white sm:w-[140px]"
    />
  );
}
