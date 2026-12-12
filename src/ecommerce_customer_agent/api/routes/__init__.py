"""FastAPI route modules."""

from ecommerce_customer_agent.api.routes.demo_auth import router as demo_auth_router
from ecommerce_customer_agent.api.routes.health import router as health_router

__all__ = ["demo_auth_router", "health_router"]
