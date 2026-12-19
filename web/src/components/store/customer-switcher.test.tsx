import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { CustomerSwitcher } from "./customer-switcher";

const chooseDemoCustomer = vi.fn(async (choice: string) => {
  void choice;
});
vi.mock("@/app/actions", () => ({
  chooseDemoCustomer: (choice: string) => chooseDemoCustomer(choice),
}));

const CUSTOMERS = [
  {
    id: "demo-0001",
    display_name: "Mei Lin (loves Knitwear)",
    segment: null,
    age_bucket: "25-34",
  },
  {
    id: "demo-0002",
    display_name: "James Okafor",
    segment: null,
    age_bucket: null,
  },
];

function openMenu() {
  fireEvent.click(screen.getByRole("button", { name: /^Shopping as/ }));
}

describe("CustomerSwitcher", () => {
  beforeEach(() => chooseDemoCustomer.mockClear());

  it("shows 'New visitor' when no customer is chosen", () => {
    render(<CustomerSwitcher customers={CUSTOMERS} currentId={null} />);
    expect(
      screen.getByRole("button", {
        name: "Shopping as New visitor",
      }),
    ).toHaveAttribute("aria-expanded", "false");
  });

  it("tells screen readers what the button does", () => {
    render(<CustomerSwitcher customers={CUSTOMERS} currentId="demo-0001" />);
    expect(
      screen.getByRole("button", { name: "Shopping as Mei Lin" }),
    ).toHaveAccessibleDescription("Change demo customer");
  });

  it("lists the customers and marks the chosen one", () => {
    render(<CustomerSwitcher customers={CUSTOMERS} currentId="demo-0001" />);
    openMenu();
    expect(screen.getByText("loves Knitwear, Age 25-34")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Mei Lin/ })).toHaveAttribute(
      "aria-current",
      "true",
    );
    expect(
      screen.getByRole("button", { name: /^James Okafor/ }),
    ).not.toHaveAttribute("aria-current");
  });

  it("stores the picked customer and closes the list", () => {
    render(<CustomerSwitcher customers={CUSTOMERS} currentId={null} />);
    openMenu();
    fireEvent.click(screen.getByRole("button", { name: /^James Okafor/ }));
    expect(chooseDemoCustomer).toHaveBeenCalledWith("demo-0002");
    expect(
      screen.queryByText("Shop as a demo customer"),
    ).not.toBeInTheDocument();
  });

  it("stores 'new' for the New visitor option", () => {
    render(<CustomerSwitcher customers={CUSTOMERS} currentId="demo-0001" />);
    openMenu();
    fireEvent.click(screen.getByRole("button", { name: /^New visitor/ }));
    expect(chooseDemoCustomer).toHaveBeenCalledWith("new");
  });

  it("does nothing when the current choice is picked again", () => {
    render(<CustomerSwitcher customers={CUSTOMERS} currentId="demo-0001" />);
    openMenu();
    fireEvent.click(screen.getByRole("button", { name: /^Mei Lin/ }));
    expect(chooseDemoCustomer).not.toHaveBeenCalled();
  });

  it("closes on Escape and on a click outside", () => {
    render(<CustomerSwitcher customers={CUSTOMERS} currentId={null} />);
    openMenu();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(
      screen.queryByText("Shop as a demo customer"),
    ).not.toBeInTheDocument();
    openMenu();
    fireEvent.pointerDown(document.body);
    expect(
      screen.queryByText("Shop as a demo customer"),
    ).not.toBeInTheDocument();
  });

  it("still offers New visitor when the customer list is empty", () => {
    render(<CustomerSwitcher customers={[]} currentId={null} />);
    openMenu();
    expect(
      screen.getByRole("button", { name: /^New visitor/ }),
    ).toBeInTheDocument();
  });
});
