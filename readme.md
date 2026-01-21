# Small prototype putting together LightRAG (for GraphRAG) and mem0 for long-term memory

## Create a conda env and install dependencies

```
conda create -n assistant-graph-mem python=3.11

conda activate assistant-graph-mem

make install
```

## Run the PostgreSQL Database + Vector + AGE

In the root folder, run the following command

```
make up
```

This will run:
- PostgreSQL Database in port 5433
- PGWeb on port 8085

## Run index and query

Inside source/index.py file, there's a config variable called BOOK_FILE that you can modify. By default, a small document about the history of Gen AI is there. Before you start indexing files, you should first create a .env file based on the .env.template available in the root folder. Fill all the necessary fields and save.

### Run the indexing

```
make index
```

### Run queries
```
make query
```

## Do you want to see your graph in a nice WebUI and chat with it?

Go to __server__ folder. Before you start the LightRAG server, you should first create a .env file based on the .env.template available in the __server__ folder. Fill all the necessary fields and save. and run the following command

```
docker compose up -d
```