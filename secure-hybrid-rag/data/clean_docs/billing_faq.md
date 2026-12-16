# Billing & Invoicing FAQ

**Document ID:** `FIN-FAQ-2026`  
**Support Routing Code:** `BILL-904`  

## Understanding Plans & Proration

Our billing model is built to scale smoothly as your team grows. When you add seats or upgrade tiers mid-cycle, we calculate charges down to the day so you only pay for the remaining portion of your current billing period. Downgrades take effect at the start of the next billing cycle to avoid mid-month feature disruption.

## Frequently Asked Questions

### 1. What plans and SKUs are available?
- **Starter (`PLAN-STR-2026`):** **\$29/month** for up to **3 seats** and **25,000** hybrid search queries.
- **Pro (`PLAN-PRO-2026`):** **\$99/month** for up to **15 seats**, semantic caching enabled, and **250,000** queries.
- **Enterprise (`PLAN-ENT-2026`):** Custom annual pricing starting at **\$1,800/month** with dedicated VPC peering and `99.95%` SLA.
- **GPU Reranker Add-On (`SKU-ADDON-GPU`):** Optional **\$150/month** per dedicated inference replica.

### 2. What are your invoice payment terms?
Pro and Enterprise annual customers may pay via ACH, wire transfer, or corporate credit card on **Net-30** terms. Invoices unpaid after **30 days** accrue a **1.5% monthly late fee** (`FIN-LATE-15`) and trigger a **7-day** grace warning before API keys are throttled to read-only mode.

### 3. How do I update tax IDs or purchase order (PO) numbers?
Navigate to **Settings → Billing → Tax & Compliance** (`#billing-tax`) and upload your W-9, W-8BEN, or VAT certificate. Changes apply to the next generated invoice (`INV-YYYY-NNNNN`). For retroactive invoice re-issuance, open a request with code `BILL-904` within **15 days** of the invoice date.
