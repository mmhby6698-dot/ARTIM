import traceback

class Sandbox:
    @staticmethod
    def execute_safely(func, *args, **kwargs):
        """
        Executes a function (like an organism's cognitive step) safely,
        catching any exceptions so the simulation engine remains stable.
        """
        try:
            return func(*args, **kwargs), None
        except Exception as e:
            tb = traceback.format_exc()
            return None, (e, tb)
