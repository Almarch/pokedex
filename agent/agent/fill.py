from qdrant_client.http import models
import uuid
from pandas import DataFrame
from tqdm.auto import tqdm
from .config import Languages, default_language
from .qdrant import qdrant, means, get_mean
from .swissknife import embed

def clean(
        flavors: DataFrame,
    ) -> DataFrame:
    # Remove soft hyphens (and the line break that follows them),
    # turn line breaks and form feeds into single spaces
    return flavors.assign(flavor_text = flavors["flavor_text"]
        .str.replace(r"\xad\s*", "", regex = True)
        .str.replace(r"\s+", " ", regex = True)
        .str.strip()
    )

async def prefill(
        flavors: DataFrame,
        language: Languages = default_language,
    ) -> None:
    # The mean vector of the raw embeddings of the given descriptions
    # is stored as the single point of mean_{language}
    collection_mean = f"mean_{language}"
    await qdrant.delete_collection(collection_name = collection_mean)

    texts = clean(flavors)["flavor_text"].tolist()
    mean = (await embed(texts, scaled = False)).mean(axis = 0)
    means[language] = mean

    await qdrant.create_collection(
        collection_name = collection_mean,
        vectors_config = models.VectorParams(
            size = len(mean),
            distance = models.Distance.COSINE
        )
    )
    await qdrant.upsert(
        collection_name = collection_mean,
        points = [models.PointStruct(id = 0, vector = mean.tolist())]
    )

async def fill(
        names: DataFrame,
        flavors: DataFrame,
        types: DataFrame,
        language: Languages = default_language,
        threshold: float = .95, # centered cosine similarity from which 2 descriptions are duplicates
    ) -> None:
    # Requires prefill: the mean vector of the language must already be stored
    collection_descriptions = f"description_{language}"
    collection_names = f"name_{language}"
    
    await qdrant.delete_collection(collection_name = collection_descriptions)
    await qdrant.delete_collection(collection_name = collection_names)

    flavors = clean(flavors)
    mean = await get_mean(language)

    await qdrant.create_collection(
        collection_name = collection_descriptions,
        vectors_config=models.VectorParams(
            size= len(mean),
            distance=models.Distance.COSINE
        )
    )
    await qdrant.create_collection(
        collection_name = collection_names,
        vectors_config = models.VectorParams(
            size = 1,
            distance = models.Distance.COSINE
        )
    )

    for id in tqdm(names["pokemon_species_id"].unique().tolist(), desc = language):
    
        # Collect the pokemon name & description
        name = names[names["pokemon_species_id"] == id]["name"].tolist()[0]
        genus = names[names["pokemon_species_id"] == id]["genus"].tolist()[0]
        types_list = types[types["pokemon_id"] == id].sort_values("slot")["name"].tolist()
        flavor_list = flavors[flavors["species_id"] == id]["flavor_text"].tolist()
        version_list = flavors[flavors["species_id"] == id]["version"].tolist()
        
        if len(flavor_list) == 0:
            continue

        # centered and normalized embeddings
        vector_list = await embed(flavor_list, language)

        # remove duplicates: each description is dropped if it is too close
        # to a description kept before it
        C = vector_list @ vector_list.T
        keep = []
        for i in range(len(flavor_list)):
            keep.append(not any(keep[j] and C[i, j] > threshold for j in range(i)))
        flavor_list = [x for i,x in enumerate(flavor_list) if keep[i]]
        version_list = [x for i,x in enumerate(version_list) if keep[i]]
        vector_list = vector_list[keep]
    
        # prepare upsert
        points = [
            models.PointStruct(
                id = uuid.uuid4().int >> 64,
                vector = vector_list[i].tolist(),
                payload={
                    "id": int(id),
                    "name": name,
                    "genus": genus,
                    "types": types_list,
                    "description": flavor_list[i],
                    "version": version_list[i],
                }
            )
            for i in range(len(flavor_list))
        ]
    
        # upsert
        await qdrant.upsert(
            collection_name = collection_descriptions,
            points = points
        )

        # also keep the pokemon name
        await qdrant.upsert(
            collection_name = collection_names,
            points=[models.PointStruct(
                id=id,
                vector=[0.0],
                payload={"name": name}
            )]
        )
