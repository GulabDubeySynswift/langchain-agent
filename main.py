from fastapi import FastAPI
from pydantic import BaseModel
from typing import Union, List

# 1. Pydantic Model for the data structure
class Item(BaseModel):
    # Required fields with type hints
    name: str
    price: float
    
    # Optional field with a default value
    is_offer: Union[bool, None] = None
    
    # Optional field with a specific description
    description: Union[str, None] = None

app = FastAPI()


# Mock database (for this simple example)
items_db = {}
next_id = 1

# 3. Define a POST endpoint to create an item
@app.post("/items/", response_model=Item)
def create_item(item: Item):
    global next_id
    item_dict = item.model_dump()
    item_dict["id"] = next_id
    items_db[next_id] = item_dict
    next_id += 1
    return item_dict

# 4. Define a GET endpoint to read a single item
@app.get("/items/{item_id}", response_model=Item)
def read_item(item_id: int):
    # Basic logic to retrieve an item
    if item_id in items_db:
        return items_db[item_id]
    
    # In a real API, you would raise an HTTPException here
    return {"error": "Item not found"}

# 5. Define a GET endpoint to read all items
@app.get("/items/", response_model=List[Item])
def read_items():
    return list(items_db.values())
