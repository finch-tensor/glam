import glam

def test():
    stmt = glam.parse_einop(
        """
            t[] = 0
            while t[] < n[]
                G[i,j] min= G[i,k] + G[k,j]
                t[] += 1
            end
        """
    )