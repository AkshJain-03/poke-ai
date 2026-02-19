import requests
from PIL import Image
from io import BytesIO

def get_pokemon_image(name):
    url = f"https://pokeapi.co/api/v2/pokemon/{name.lower()}"
    res = requests.get(url)

    if res.status_code != 200:
        return None

    data = res.json()
    img_url = data["sprites"]["other"]["official-artwork"]["front_default"]

    img_res = requests.get(img_url)
    img = Image.open(BytesIO(img_res.content))
    return img_url
