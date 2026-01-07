
import socket
import json
import time
import datetime

def get_cur_date():
    t_delta = datetime.timedelta(hours = 9)
    JST = datetime.timezone(t_delta, 'JST')
    now = datetime.datetime.now(JST)
    #now = datetime.datetime.now()
    return now

def getAddr(name):
    with open("system.json", "r") as file:
        root = json.load(file)
    data = root[name]
    ip = data['ip']
    port = data['port']
    return ip, port

class PaMsg:
    def __init__(self,name=None,server=None,params=None):
        self.addr = None

        self.name = ''
        if name is not None:
            self.name = name

        self.server = False
        if server is not None:
            self.server = server

        if params is not None:
            self.name = params.get('name', self.name)
            self.server = params.get('server', self.server)

        else:
            with open("system.json", "r") as file:
                root = json.load(file)
            params = root[name]

        port = params['port']

        self.so = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if self.server:
            ip = socket.gethostbyname('') 
            addr = ip, port
            self.so.bind( addr )
        else:
            ip = params['ip']
            self.addr = ip, port

        #print( f'name: {self.name} server:{self.server} ip:{ip} port:{port}' )

        self.so.setblocking(False)

    # コマンド送信
    def sendCmd(self,data,need_reply=False):
        #cmd1 = ''
        MsgID1 = ''
        if need_reply:
            #cmd1 = data['cmd']
            MsgID1 = get_cur_date().strftime("%y%m%d%H%M%S")
            data['MsgID'] = MsgID1
        st = json.dumps( data )
        bytes = st.encode('utf-8')
    
        start = time.time()
        self.so.sendto( bytes, self.addr )
        data = None

        reply = {}
        RecvTimeout = 1
        Retry = 10
        n = 0
        while True:
            need_retry = False
            try:
                data, addr = self.so.recvfrom(4096)

                data = data.decode('utf-8')
                #print('data:' + data)

                reply = json.loads( data )
                #print('reply:' + str(reply))

                if need_reply:
                    #cmd2 = reply['reply']
                    #if cmd1 != cmd2:
                    #    need_retry = True
                    MsgID2 = reply.get('MsgID', '')
                    if MsgID1 != MsgID2:
                        need_retry = True

            except BlockingIOError:
                if need_reply:
                    need_retry = True
                else:
                    print(self.name + ':socket block')
            except UnicodeDecodeError:
                print(self.name + ':UnicodeDecodeError')
            except:
                print(self.name + ':sendCmd:error')

            if need_retry == False:
                break
            cur = time.time()
            if (cur - start) >= RecvTimeout:
                if n >= Retry:
                    print(self.name + ':timeout' + st)
                    break

                start = time.time()
                self.so.sendto( bytes, self.addr )
                data = None
                n += 1
                print(self.name + ':Retry' + str(n))

            time.sleep(0.1)

        return reply

    # 返信
    # serverモード時のみ呼び出す事
    def sendReply(self,addr,cmd,data):
        data['reply'] = cmd
        st = json.dumps( data )
        self.so.sendto( st.encode('utf-8'), addr )

    # コマンド受付け
    # serverモード時のみ呼び出す事
    def recvCmd(self):
        try:
            data, addr = self.so.recvfrom(4096)

            data = data.decode('utf-8')
            #print( 'recv:' + str(data) )
            data = json.loads( data )

            if 'cmd' in data:
                cmd = data.pop('cmd')
                return cmd, data, addr

        except BlockingIOError:
            #print('socket block')
            pass
        except Exception as e:
            print( e )
        return None, None, None
