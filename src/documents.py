"""Sample documents and a small local document loader."""

from __future__ import annotations

from pydantic import BaseModel


class Document(BaseModel):
    """A local text document with a source label."""

    source: str
    text: str


def load_documents() -> list[Document]:
    """Load three short policy and FAQ documents."""

    return [
        Document(
            source="refund_policy.txt",
            text=(
                "Customers may request a refund within 30 days of purchase. "
                "The original receipt is required. Refunds are issued to the "
                "original payment method."
            ),
        ),
        Document(
            source="account_access.txt",
            text=(
                "To reset a forgotten password, select Forgot Password on the "
                "sign-in page. A reset link is sent to the account email and "
                "expires after 15 minutes."
            ),
        ),
        Document(
            source="support_hours.txt",
            text=(
                "Customer support is available Monday through Friday from 9 AM "
                "to 5 PM local time. Messages received outside those hours are "
                "answered on the next business day."
            ),
        ),
    ]

