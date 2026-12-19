import { describe, expect, it } from "vitest";

import {
  customerDetails,
  initials,
  isValidCustomerChoice,
  NEW_VISITOR,
  parseCustomerCookie,
  splitDisplayName,
} from "./demo-customer";

describe("parseCustomerCookie", () => {
  it("returns the customer id", () => {
    expect(parseCustomerCookie("demo-0007")).toBe("demo-0007");
  });

  it("treats a missing cookie or 'new' as a new visitor", () => {
    expect(parseCustomerCookie(undefined)).toBeNull();
    expect(parseCustomerCookie("")).toBeNull();
    expect(parseCustomerCookie(NEW_VISITOR)).toBeNull();
  });

  it("treats a malformed value as a new visitor", () => {
    expect(parseCustomerCookie("demo 7; drop")).toBeNull();
    expect(parseCustomerCookie("x".repeat(65))).toBeNull();
  });
});

describe("isValidCustomerChoice", () => {
  it("accepts ids and 'new', rejects anything else", () => {
    expect(isValidCustomerChoice("demo-0001")).toBe(true);
    expect(isValidCustomerChoice(NEW_VISITOR)).toBe(true);
    expect(isValidCustomerChoice("<script>")).toBe(false);
    expect(isValidCustomerChoice("")).toBe(false);
  });
});

describe("display helpers", () => {
  it("splits the note in brackets off the name", () => {
    expect(splitDisplayName("Mira (loves Knitwear)")).toEqual({
      name: "Mira",
      note: "loves Knitwear",
    });
    expect(splitDisplayName("Mei Lin")).toEqual({
      name: "Mei Lin",
      note: null,
    });
  });

  it("makes initials from one or two words", () => {
    expect(initials("Mei Lin")).toBe("ML");
    expect(initials("Mira")).toBe("MI");
  });

  it("joins the note and the age band", () => {
    expect(
      customerDetails({
        id: "demo-1",
        display_name: "Mira (loves Knitwear)",
        segment: null,
        age_bucket: "25-34",
      }),
    ).toBe("loves Knitwear, Age 25-34");
  });
});
