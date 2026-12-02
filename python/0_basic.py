import warp as wp

wp.init()

@wp.kernel
def simple_kernel(
    a: wp.array[wp.vec3], 
    b: wp.array[wp.vec3], 
    c: wp.array[float]): 

    #get thread index
    tid = wp.tid()

    #load two vec3s
    x = a[tid]
    y = b[tid]

    #compute the dot product between vectors
    r = wp.dot(x, y)

    #write result back to memory
    c[tid] = r


wp.launch(kernel=simple_kernel, 
          dim=1024, 
          inputs=[a, b, c], 
          device="cuda")

i = wp.tid()

