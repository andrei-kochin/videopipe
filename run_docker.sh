#!/bin/sh

if ! docker image inspect videopipe:src72 > /dev/null 2>&1; then
    docker image build -t videopipe:src72 .
fi

if ! docker image inspect videopipe:src72 > /dev/null 2>&1; then
    echo "Error: Docker image videopipe:src72 could not be built."
    exit 1
fi

docker container run -it \
--device=/dev/kfd --device=/dev/dri \
--mount type=bind,src=.,dst=/workspace/videopipe \
--group-add video --security-opt seccomp=unconfined \
--rm videopipe:src72