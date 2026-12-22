from pydantic import BaseModel  # For data validation
from typing import Optional  # For optional model attributes

# Define Pydantic Models

# Define the UserQuery Model
class UserQuery(BaseModel):
    query: str  # (Define a string field for storing user queries)

# Define the Product model with fields like id, name, brand, category, price, etc.
class Product(BaseModel):
    id: Optional[str] = None  # (Unique product identifier)
    name: Optional[str] = None  # (Product name)
    brand: Optional[str] = None  # (Brand name)
    category: Optional[str] = None  # (Product category, e.g., Electronics, Clothing)
    price: Optional[float] = None  # (Product price)
    description: Optional[str] = None  # (Brief product description)
    stock: Optional[int] = None  # (Available stock quantity)
    rating: Optional[float] = None  # (Customer rating out of 5)

# Define a model for storing customer reviews
class Review(BaseModel):
    product_id: Optional[str] = None # (Unique product identifier)
    rating: Optional[float] = None # (customer rating)
    text: Optional[str] = None # (customer feedback)
    date: Optional[str] = None #(review date)

# Define a model for storing store policies
class StorePolicy(BaseModel):
    policy_type: Optional[str] = None # (store policy type, e.g., Returns, Warranty)
    description: Optional[str] = None # (Policy type description)
    conditions: Optional[str] = None # (Conditions for policy type)
    timeframe: Optional[int] = None # (number of days)