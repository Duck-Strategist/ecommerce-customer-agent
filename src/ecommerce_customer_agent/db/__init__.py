"""Database layer: declarative base, ORM models, and async session management."""

from ecommerce_customer_agent.db.base import Base
from ecommerce_customer_agent.db.models.audit_log import AuditLog
from ecommerce_customer_agent.db.models.conversation import Conversation, Message
from ecommerce_customer_agent.db.models.lease import ThreadExecutionLease
from ecommerce_customer_agent.db.models.order import Order, OrderItem, Product, ProductSku
from ecommerce_customer_agent.db.models.user import User
from ecommerce_customer_agent.db.session import (
    DatabaseManager,
    create_async_db_engine,
    create_session_factory,
)

__all__ = [
    "AuditLog",
    "Base",
    "Conversation",
    "DatabaseManager",
    "Message",
    "Order",
    "OrderItem",
    "Product",
    "ProductSku",
    "ThreadExecutionLease",
    "User",
    "create_async_db_engine",
    "create_session_factory",
]
