CC      ?= gcc
CFLAGS  ?= -std=c11 -O3 -march=native -ffast-math -funroll-loops -Wall -Wextra -Wno-unused-function
SRCS     = src/main.c src/ls_pool.c src/ls_gguf.c src/ls_kernels.c src/ls_graph.c src/ls_tokenizer.c src/ls_sampler.c src/ls_json.c src/ls_server.c

ifeq ($(OS),Windows_NT)
  TARGET  = lserver.exe
  LDFLAGS = -lws2_32 -lm
else
  TARGET  = lserver
  LDFLAGS = -lpthread -lm
endif

all: $(TARGET)

$(TARGET): $(SRCS) src/*.h
	$(CC) $(CFLAGS) $(SRCS) -o $(TARGET) $(LDFLAGS)

portable:
	$(CC) -std=c11 -O3 -Wall -Wextra -Wno-unused-function $(SRCS) -o $(TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGET) lserver lserver.exe
