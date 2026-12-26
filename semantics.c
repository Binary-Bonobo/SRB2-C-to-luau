/* Small focused fixture for code-generation paths not obvious in game files. */
typedef struct c2luau_fixture_s {
    int x;
    unsigned char pixels[4];
    void (*callback)(int);
    char **string_table;
    void *opaque;
} c2luau_fixture_t;

static int c2luau_static_counter = 3;

void c2luau_fixture_callback(int value)
{
    c2luau_static_counter += value;
}

int c2luau_fixture_run(c2luau_fixture_t *fixture, unsigned char *bytes)
{
    int local_value = 1;
    int *local_pointer = &local_value;
    fixture->callback = c2luau_fixture_callback;
    fixture->callback(2);
    switch (fixture->x) {
        case 1:
            local_value += 2;
        case 2:
            local_value *= 3;
            break;
        default:
            local_value = 0;
    }
    bytes[1] = (unsigned char)local_value;
    return *local_pointer + (int)((bytes + 3) - bytes);
}
